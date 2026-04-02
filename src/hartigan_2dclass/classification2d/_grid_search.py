import cryojax.ndimage as cxim
import cryojax.simulator as cxs
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Complex, Float, Int

from ._mask import MaskOperator
from ._rotation_op import RotateFFT


class AngleGridSearch(eqx.Module):
    base_res: Int[Array, ""]
    base_angles: Float[Array, " n_base_angles"]
    base_indices: Int[Array, " n_base_angles"]
    n_candidates: int
    n_rounds: int
    frequency_grid: Float[Array, " y_dim x_dim 2"]
    mask_operator: MaskOperator

    def __init__(
        self,
        image_config: cxs.BasicImageConfig,
        mask_operator: MaskOperator,
        base_res: int | Int[Array, ""] = 1,
        n_candidates: int = 6,
        n_rounds: int = 5,
    ):
        self.n_candidates = n_candidates
        self.n_rounds = n_rounds
        self.mask_operator = mask_operator
        self.frequency_grid = image_config.get_frequency_grid(physical=False, full=True)
        self.base_res = jnp.asarray(base_res)
        self.base_angles = jnp.rad2deg(grid_s1(resol=base_res))
        self.base_indices = jnp.arange(len(self.base_angles))

    def step(self, losses, curr_ind, curr_res):
        next_ind, next_angles = get_best_neighbors(
            losses, curr_ind, n_candidates=self.n_candidates, curr_res=curr_res
        )
        return next_ind, next_angles, losses

    def search(self, target_image_fft, ref_image_fft):
        losses = loss_fn(
            self.base_angles,
            target_image_fft,
            ref_image_fft,
            self.frequency_grid,
            self.mask_operator,
        )

        next_ind, next_angles = get_best_neighbors(
            losses,
            self.base_indices,
            n_candidates=self.n_candidates,
            curr_res=self.base_res,
        )
        curr_res = self.base_res + 1
        for i in range(self.n_rounds):
            losses = loss_fn(
                next_angles,
                target_image_fft,
                ref_image_fft,
                self.frequency_grid,
                self.mask_operator,
            )

            next_ind, next_angles, losses = self.step(losses, next_ind, curr_res)
            curr_res += 1

        losses = loss_fn(
            next_angles,
            target_image_fft,
            ref_image_fft,
            self.frequency_grid,
            self.mask_operator,
        )
        best_angle = next_angles[losses.argmax()]
        return best_angle


def grid_s1(resol: Int[Array, ""]) -> Float[Array, " n_angles"]:
    Npix = 6 * 2**resol
    dt = 2 * jnp.pi / Npix
    grid = jnp.arange(Npix) * dt + dt / 2
    return grid


def get_neight_at_next_res(
    curr_ind: Int[Array, " n_ind"], curr_res: Int[Array, ""]
) -> tuple[Int[Array, " n_ind 2"], Float[Array, " n_ind 2"]]:
    n_angles = 6 * 2 ** (curr_res + 1)
    angles_per_bin = 2 * jnp.pi / n_angles

    next_ind = jnp.stack((curr_ind * 2, curr_ind * 2 + 1), axis=1)
    next_ind = jnp.where(next_ind < 0, next_ind + n_angles, next_ind)
    next_angles = next_ind * angles_per_bin + angles_per_bin / 2

    return next_ind, jnp.rad2deg(next_angles)


def get_best_neighbors(
    losses: Float[Array, " n_angles"],
    angle_indices: Int[Array, " n_angles"],
    n_candidates: int,
    curr_res: Int[Array, ""],
) -> tuple[Int[Array, " n_neighs"], Float[Array, " n_neighs"]]:
    _, top_k_ind = jax.lax.top_k(losses, n_candidates)
    best_indices = angle_indices[top_k_ind]
    next_indices, next_angles = get_neight_at_next_res(best_indices, curr_res)
    return next_indices.flatten(), next_angles.flatten()


@eqx.filter_vmap(in_axes=(0, None, None, None, None))
def loss_fn(
    angle: Float[Array, ""],
    image1_fft: Complex[Array, " y_dim x_dim"],
    image2_fft: Complex[Array, " y_dim x_dim"],
    grid: Float[Array, " y_dim x_dim"],
    mask_operator: MaskOperator,
) -> Float[Array, ""]:
    rotation_op = RotateFFT(angle, grid, image1_fft.dtype, order=0)
    image1_rot_fft = rotation_op.mv(image1_fft)
    image1_rot = mask_operator.apply_to_real_image(cxim.ifftn(image1_rot_fft).real)
    image2 = mask_operator.apply_to_real_image(cxim.ifftn(image2_fft).real)

    # crosscorr = image1_rot_fft * jnp.conj(image2_fft)
    # num = jnp.abs((cxim.ifftn(crosscorr))).max()
    # denom = jnp.sqrt(
    #     jnp.sum(jnp.abs(image1_rot_fft) ** 2) * jnp.sum(jnp.abs(image2_fft) ** 2)
    # )

    # return num / denom

    num = jnp.abs(jnp.sum(image1_rot * image2))
    denom = jnp.sqrt(jnp.sum(jnp.abs(image1_rot) ** 2) * jnp.sum(jnp.abs(image2) ** 2))
    return num / denom
