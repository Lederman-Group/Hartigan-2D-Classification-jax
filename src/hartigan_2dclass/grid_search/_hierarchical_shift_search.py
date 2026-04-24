import equinox as eqx
import jax
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from jaxtyping import Array, Complex, Float

from hartigan_2dclass.operators import FourierMask, PhaseShiftFFT

from ._base_grid_search import AbstractGridSearch


class HierarchicalShiftSearch(AbstractGridSearch, strict=True):
    """Coarse-to-fine 2D shift search maximizing normalized cross-correlation.

    Builds an initial uniform grid of shifts over [-search_range, search_range]^2
    at `initial_grid_spacing` resolution, keeps the `n_candidates` best candidates, then
    refines around them at `refinement_factor`-finer resolution, repeating for
    `n_rounds` rounds.

    Shift convention: shift[0] translates along columns (x), shift[1] along
    rows (y) — matches the `offset` argument in cryojax's `PhaseShiftFFT`.

    With the defaults (search_range=32, initial_grid_spacing=8, refinement_factor=2,
    n_rounds=3) the search reaches 1-pixel resolution and evaluates ~460
    shifts vs ~4000 in a brute-force 1-pixel scan.
    """

    frequency_grid: Float[Array, "y_dim x_dim 2"]
    mask_operator: FourierMask
    search_range: int
    initial_grid_spacing: float
    n_candidates: int
    n_rounds: int
    refinement_factor: int

    def __init__(
        self,
        frequency_grid: Float[Array, "y_dim x_dim 2"],
        mask_array: Float[Array, "y_dim x_dim"],
        *,
        search_range_in_pixels: int = 32,
        initial_grid_spacing: float = 8.0,
        n_candidates: int = 5,
        n_rounds: int = 5,
        refinement_factor: int = 2,
    ):
        """**Arguments:**

        - `frequency_grid`: Frequency grid in pixels or angstroms (e.g. from
            `cxim.make_frequency_grid` with `outputs_rfftfreqs=False`).
        - `mask_operator`: Applied to both image and shifted template before
            computing the correlation.
        - `search_range`: Half-width of the initial search grid in pixels.
        - `initial_grid_spacing`: Grid spacing at the coarsest level in pixels.
        - `n_candidates`: Candidates kept after each level.
        - `n_rounds`: Refinement rounds after the initial coarse search.
            With initial_grid_spacing=8 and refinement_factor=2, n_rounds=3 reaches
            1-pixel resolution (8 → 4 → 2 → 1).
        - `refinement_factor`: Factor by which step size is divided each round.
        """
        self.frequency_grid = jnp.asarray(frequency_grid)
        self.mask_operator = FourierMask(mask_array)
        self.search_range = search_range_in_pixels
        self.initial_grid_spacing = initial_grid_spacing
        self.n_candidates = n_candidates
        self.n_rounds = n_rounds
        self.refinement_factor = refinement_factor

    def search(
        self,
        image_fft: Complex[Array, "y_dim x_dim"],
        template_fft: Complex[Array, "y_dim x_dim"],
        *,
        n_shifts_in_parallel: int = 1,
    ) -> tuple[Float[Array, "2"], Float[Array, ""]]:
        """Find the shift that maximises normalised cross-correlation.

        **Arguments:**

        - `image_fft`: The Fourier transform of the noisy observed image.
        - `template_fft`: The Fourier transform of the centred reference template.

        **Returns:**

        Estimated shift `[shift_x, shift_y]` in pixels (same units as
        `frequency_grid`).
        """

        # Initial coarse grid ─────────────────────────────────────────────────
        grid_1d = jnp.arange(
            -self.search_range, self.search_range + 1e-9, self.initial_grid_spacing
        )
        gx, gy = jnp.meshgrid(grid_1d, grid_1d)
        candidates = jnp.stack([gx.ravel(), gy.ravel()], axis=1)  # (N, 2)

        curr_grid_spacing = float(self.initial_grid_spacing)
        corrs = _compute_correlation_batch(
            candidates,
            image_fft,
            template_fft,
            self.mask_operator,
            self.frequency_grid,
            batch_size=n_shifts_in_parallel,
        )

        # Refinement rounds ───────────────────────────────────────────────────
        for _ in range(self.n_rounds):
            k = min(self.n_candidates, candidates.shape[0])
            _, top_idx = jax.lax.top_k(corrs, k)
            top_candidates = candidates[top_idx]
            candidates, curr_grid_spacing = _refine_candidates(
                top_candidates, curr_grid_spacing, self.refinement_factor
            )
            corrs = _compute_correlation_batch(
                candidates,
                image_fft,
                template_fft,
                self.mask_operator,
                self.frequency_grid,
                batch_size=n_shifts_in_parallel,
            )

        return candidates[jnp.argmax(corrs)], corrs.max()


def _refine_candidates(
    top_candidates: Float[Array, "k 2"],
    curr_grid_spacing: float,
    refinement_factor: int,
) -> tuple[Float[Array, "n 2"], float]:
    """Build a finer candidate grid around each top candidate.

    Searches within ±step of each candidate at resolution step/refinement_factor.
    Returns (k * (2*refinement_factor+1)^2, 2) candidates (no deduplication,
    keeps shapes static for JIT).
    """
    next_grid_spacing = curr_grid_spacing / refinement_factor
    offsets_1d = jnp.arange(
        -next_grid_spacing, curr_grid_spacing + 1e-9, next_grid_spacing
    )
    dx, dy = jnp.meshgrid(offsets_1d, offsets_1d)
    deltas = jnp.stack([dx.ravel(), dy.ravel()], axis=1)  # (m, 2)
    # (k, 1, 2) + (1, m, 2) → (k*m, 2)
    new_candidates = (top_candidates[:, None, :] + deltas[None, :, :]).reshape(-1, 2)
    return new_candidates, next_grid_spacing


@eqx.filter_vmap(in_axes=(0, None, None, None, None))
def _compute_correlation(
    shift: Float[Array, "2"],
    image_fft: Complex[Array, "y_dim x_dim"],
    template_fft: Complex[Array, "y_dim x_dim"],
    mask_operator: FourierMask,
    frequency_grid: Float[Array, "y_dim x_dim 2"],
):
    shift_op = PhaseShiftFFT(offset=shift, frequency_grid=frequency_grid)
    shifted_template_fft = shift_op.mv(template_fft)

    image_fft_m = mask_operator(image_fft)
    template_fft_m = mask_operator(shifted_template_fft)

    num = jnp.abs(jnp.sum(image_fft_m * template_fft_m.conj()))
    den = jnp.linalg.norm(image_fft_m) * jnp.linalg.norm(template_fft_m)
    return num / den


@eqx.filter_jit
def _compute_correlation_batch(
    shifts: Float[Array, "n 2"],
    image_fft: Complex[Array, "y_dim x_dim"],
    template_fft: Complex[Array, "y_dim x_dim"],
    mask_operator: FourierMask,
    frequency_grid: Float[Array, "y_dim x_dim 2"],
    *,
    batch_size,
):
    return filter_bmap(
        lambda x: _compute_correlation(
            x, image_fft, template_fft, mask_operator, frequency_grid
        ),
        shifts,
        batch_size=batch_size,
    )
