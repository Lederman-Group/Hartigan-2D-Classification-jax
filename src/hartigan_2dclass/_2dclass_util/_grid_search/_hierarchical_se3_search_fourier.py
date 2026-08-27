import abc
from typing import Any
from typing_extensions import override

import cryojax.ndimage as cxim
import equinox as eqx
import jax
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float, Int

from hartigan_2dclass.core import Class2DAverage
from hartigan_2dclass.operators import FourierMask, PhaseShiftFFT, RotateFFT

from ...jax_util import safe_divide
from .._averaging_tool import convert_class_averages_to_array
from ._base_grid_search import AbstractGridSearch
from ._grid_search_utils import (
    _get_best_neighbors,
    _grid_s1,
)


class AbstractHierarchicalSE3Search(AbstractGridSearch, strict=True):
    """Coarse-to-fine in-plane rotation search over a hierarchical S1 grid.

    The whole coarse-to-fine loop lives here: `search` scores the base grid,
    keeps the `n_candidates` best angles, refines them to the next resolution
    (`step`), and repeats for `n_rounds`. Subclasses only implement
    `compute_losses` — the hook that scores a batch of candidate angles
    against an image. This mirrors the template-method pattern: the base class
    owns the orchestration, the subclass fills in the one varying step.
    """

    base_res: eqx.AbstractVar[Int[Array, ""]]
    base_angles: eqx.AbstractVar[Float[Array, " n_base_angles"]]
    base_indices: eqx.AbstractVar[Int[Array, " n_base_angles"]]
    n_candidates: eqx.AbstractVar[int]
    n_rounds: eqx.AbstractVar[int]
    shift_search_range_in_A: eqx.AbstractVar[Float[Array, ""]]

    @abc.abstractmethod
    def compute_losses(
        self,
        angles: Float[Array, " n_angles"],
        image_fft: Complex[Array, "y_dim x_dim"],
        ctf: Float[Array, "y_dim x_dim"],
        class_average: Class2DAverage,
        image_config: BasicImageConfig,
        rotation_options: dict[str, Any],
        mask: FourierMask,
        shift_search_area: Float[Array, ""],
        n_angles_in_parallel: int = 1,
    ) -> tuple[Float[Array, " n_angles 2"], Float[Array, " n_angles"]]:
        """Score each candidate angle, returning `(shifts, losses)`.

        `shifts[i]` is the optimal translation found for `angles[i]` (zeros when
        the subclass does not estimate shifts) and `losses[i]` its score.
        """
        raise NotImplementedError

    def step(
        self,
        losses: Float[Array, " n_angles"],
        curr_ind: Int[Array, " n_angles"],
        curr_res: Int[Array, ""],
    ) -> tuple[Int[Array, " n_neighs"], Float[Array, " n_neighs"]]:
        """Keep the best candidates and expand them to the next resolution."""
        next_ind, next_angles = _get_best_neighbors(
            losses, curr_ind, n_candidates=self.n_candidates, curr_res=curr_res
        )
        return next_ind, next_angles

    @override
    def search(
        self,
        image_fft: Complex[Array, "y_dim x_dim"],
        ctf: Float[Array, "y_dim x_dim"],
        class_average: Class2DAverage,
        image_config: BasicImageConfig,
        rotation_options: dict[str, Any],
        mask: FourierMask,
        *,
        n_angles_in_parallel: int = 1,
    ) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, " 2"]]:
        coordinate_grid = image_config.get_coordinate_grid(physical=True)
        shift_search_area = cxim.Rectangular2DCosineMask(
            coordinate_grid,
            x_width=self.shift_search_range_in_A * 2,
            y_width=self.shift_search_range_in_A * 2,
            rolloff_width=0.1,
        ).get()

        _, losses = self.compute_losses(
            self.base_angles,
            image_fft,
            ctf,
            class_average,
            image_config,
            rotation_options,
            mask,
            shift_search_area,
            n_angles_in_parallel,
        )

        next_ind, next_angles = _get_best_neighbors(
            losses,
            self.base_indices,
            n_candidates=self.n_candidates,
            curr_res=self.base_res,
        )

        def body_fun(i, carry):
            next_ind, next_angles = carry
            _, losses = self.compute_losses(
                next_angles,
                image_fft,
                ctf,
                class_average,
                image_config,
                rotation_options,
                mask,
                shift_search_area,
                n_angles_in_parallel,
            )
            # Round i refines the grid at resolution base_res + 1 + i.
            curr_res = self.base_res + 1 + i
            return self.step(losses, next_ind, curr_res)

        _, next_angles = jax.lax.fori_loop(
            0, self.n_rounds, body_fun, (next_ind, next_angles)
        )

        shifts, losses = self.compute_losses(
            next_angles,
            image_fft,
            ctf,
            class_average,
            image_config,
            rotation_options,
            mask,
            shift_search_area,
            n_angles_in_parallel,
        )
        best_idx = losses.argmin()
        return losses[best_idx], next_angles[best_idx], shifts[best_idx]


class LloydHierarchicalSE3Search(AbstractHierarchicalSE3Search, strict=True):
    """Rotation search that also estimates the optimal shift per angle.

    For each candidate angle, the shift maximising the normalised
    cross-correlation is found within `shift_search_range_in_A` of the origin.
    """

    base_res: Int[Array, ""]
    base_angles: Float[Array, " n_base_angles"]
    base_indices: Int[Array, " n_base_angles"]
    n_candidates: int
    n_rounds: int
    shift_search_range_in_A: Float[Array, ""]

    def __init__(
        self,
        shift_search_range_in_A: float,
        base_res: int = 1,
        n_candidates: int = 6,
        n_rounds: int = 5,
    ):
        self.n_candidates = n_candidates
        self.n_rounds = n_rounds
        self.base_res = jnp.asarray(base_res)
        self.base_angles = jnp.rad2deg(_grid_s1(resol=base_res))
        self.base_indices = jnp.arange(len(self.base_angles))
        self.shift_search_range_in_A = jnp.asarray(shift_search_range_in_A)

    @override
    def compute_losses(
        self,
        angles: Float[Array, " n_angles"],
        image_fft: Complex[Array, "y_dim x_dim"],
        ctf: Float[Array, "y_dim x_dim"],
        class_average: Class2DAverage,
        image_config: BasicImageConfig,
        rotation_options: dict[str, Any],
        mask: FourierMask,
        shift_search_area: Float[Array, ""],
        n_angles_in_parallel: int = 1,
    ) -> tuple[Float[Array, " n_angles 2"], Float[Array, " n_angles"]]:
        return filter_bmap(
            lambda x: _compute_lloyd_loss_marg_over_angles_and_shifts(
                x,
                image_fft,
                ctf,
                class_average,
                shift_search_area,
                image_config,
                rotation_options,
                mask,
            ),
            angles,
            batch_size=n_angles_in_parallel,
        )


class HartiganHierarchicalSE3Search(AbstractHierarchicalSE3Search, strict=True):
    """Rotation search evaluated at zero shift.

    Each candidate angle is scored by the normalised cross-correlation at the
    origin; no translation is estimated (the returned shifts are all zero).
    """

    base_res: Int[Array, ""]
    base_angles: Float[Array, " n_base_angles"]
    base_indices: Int[Array, " n_base_angles"]
    n_candidates: int
    n_rounds: int
    shift_search_range_in_A: Float[Array, ""]

    def __init__(
        self,
        shift_search_range_in_A: float,
        base_res: int = 1,
        n_candidates: int = 6,
        n_rounds: int = 5,
    ):
        self.n_candidates = n_candidates
        self.n_rounds = n_rounds
        self.base_res = jnp.asarray(base_res)
        self.base_angles = jnp.rad2deg(_grid_s1(resol=base_res))
        self.base_indices = jnp.arange(len(self.base_angles))
        self.shift_search_range_in_A = jnp.asarray(shift_search_range_in_A)

    @override
    def compute_losses(
        self,
        angles: Float[Array, " n_angles"],
        image_fft: Complex[Array, "y_dim x_dim"],
        ctf: Float[Array, "y_dim x_dim"],
        class_average: Class2DAverage,
        image_config: BasicImageConfig,
        rotation_options: dict[str, Any],
        mask: FourierMask,
        shift_search_area: Float[Array, " y_dim x_dim"],
        n_angles_in_parallel: int = 1,
    ) -> tuple[Float[Array, " n_angles 2"], Float[Array, " n_angles"]]:
        return filter_bmap(
            lambda x: _compute_hartigan_loss_marg_over_angles_and_shifts(
                x,
                image_fft,
                ctf,
                class_average,
                shift_search_area,
                image_config,
                rotation_options,
                mask,
            ),
            angles,
            batch_size=n_angles_in_parallel,
        )
        # return filter_bmap(
        #     lambda x: _compute_lloyd_loss_marg_over_angles_and_shifts(
        #         x,
        #         image_fft,
        #         ctf,
        #         class_average,
        #         shift_search_area,
        #         image_config,
        #         rotation_options,
        #         mask,
        #     ),
        #     angles,
        #     batch_size=n_angles_in_parallel,
        # )


@eqx.filter_vmap(in_axes=(0, None, None, None, None, None, None, None))
def _compute_hartigan_loss_marg_over_angles_and_shifts(
    angle: Float[Array, ""],
    target_image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    class_average: Class2DAverage,
    shift_search_area: Float[Array, " y_dim x_dim"],
    image_config: BasicImageConfig,
    rotation_options: dict[str, Any],
    mask: FourierMask,
) -> tuple[Float[Array, " 2"], Float[Array, ""]]:
    frequency_grid = image_config.get_frequency_grid(
        physical=False, full=False, padding=False
    )
    rotation_op_complex = RotateFFT(
        angle, frequency_grid, class_average.rhs.dtype, **rotation_options
    )
    # The CTF lives in Fourier space already, so it must be rotated without the
    # fftshift phase -- see `RotateFFT.applies_fftshift_phase`.
    rotation_op_real = RotateFFT(
        angle,
        frequency_grid,
        ctf.dtype,
        applies_fftshift_phase=False,
        **rotation_options,
    )

    class_average_as_array = convert_class_averages_to_array(class_average)

    rot_class_average = ctf * rotation_op_complex.mv(class_average_as_array)
    rot_class_average = mask(rot_class_average)
    target_image_fft_m = mask(target_image_fft)

    optimal_shift, _ = _estimate_optimal_shift_through_crosscorr(
        target_image_fft_m,
        rot_class_average,
        shift_search_area,
        image_config,
    )
    shift_op = PhaseShiftFFT(
        optimal_shift,
        frequency_grid / image_config.pixel_size,
    )

    residual = target_image_fft_m - shift_op.mv(rot_class_average)

    adj_ctf2 = rotation_op_real.adj_mv(ctf**2)
    t1 = jnp.sum(jnp.abs(residual) ** 2)

    t21 = class_average.lhs + adj_ctf2
    t22 = rotation_op_complex.adj_mv(shift_op.adj_mv(ctf * residual))
    t2 = jnp.sum(jnp.abs(safe_divide(t22, jnp.sqrt(t21))) ** 2)

    hart_score = t1 - t2

    return optimal_shift, hart_score


@eqx.filter_vmap(in_axes=(0, None, None, None, None, None, None, None))
def _compute_lloyd_loss_marg_over_angles_and_shifts(
    angle: Float[Array, ""],
    target_image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    class_average: Class2DAverage,
    shift_search_area: Float[Array, " y_dim x_dim"],
    image_config: BasicImageConfig,
    rotation_options: dict[str, Any],
    mask: FourierMask,
) -> tuple[Float[Array, " 2"], Float[Array, ""]]:
    frequency_grid = image_config.get_frequency_grid(
        physical=False, full=False, padding=False
    )
    rotation_op = RotateFFT(
        angle, frequency_grid, class_average.rhs.dtype, **rotation_options
    )
    class_average_as_array = convert_class_averages_to_array(class_average)

    rot_class_average = ctf * rotation_op.mv(class_average_as_array)
    rot_class_average = mask(rot_class_average)
    target_image_fft_m = mask(target_image_fft)

    optimal_shift, _ = _estimate_optimal_shift_through_crosscorr(
        target_image_fft_m,
        rot_class_average,
        shift_search_area,
        image_config,
    )
    shift_op = PhaseShiftFFT(
        optimal_shift,
        frequency_grid / image_config.pixel_size,
    )

    residual = target_image_fft_m - shift_op.mv(rot_class_average)
    loss = jnp.sum(jnp.abs(residual) ** 2)

    return optimal_shift, loss


def _estimate_optimal_shift_through_crosscorr(
    target_image_fft: Complex[Array, "y_dim x_dim"],
    template_image_fft: Complex[Array, "y_dim x_dim"],
    shift_search_area: Float[Array, " y_dim x_dim"],
    image_config: BasicImageConfig,
) -> tuple[Float[Array, " 2"], Float[Array, ""]]:
    cross_corr_image = jnp.abs(
        jnp.fft.irfftn(target_image_fft * template_image_fft.conj())
    )
    cross_corr_image = jnp.fft.fftshift(cross_corr_image)

    cross_corr_image = jnp.where(shift_search_area > 1e-3, cross_corr_image, -jnp.inf)

    max_idx_raveled = jnp.argmax(cross_corr_image)
    max_idx = jnp.unravel_index(max_idx_raveled, cross_corr_image.shape)

    coordinate_grid = image_config.get_coordinate_grid(physical=True)
    optimal_shift = coordinate_grid[max_idx]
    return optimal_shift, cross_corr_image[max_idx]
