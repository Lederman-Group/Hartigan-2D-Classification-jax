import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from ._mask import MaskOperator
from ._rotation_op import Rotate


class AngleGridSearch(eqx.Module):
    base_res: Int[Array, ""]
    base_angles: Float[Array, " n_base_angles"]
    base_indices: Int[Array, " n_base_angles"]
    n_candidates: int
    n_rounds: int
    coordinate_grid: Float[Array, " y_dim x_dim 2"]
    mask_operator: MaskOperator

    def __init__(
        self,
        coordinate_grid: Float[Array, " y_dim x_dim 2"],
        mask_operator: MaskOperator,
        base_res: int | Int[Array, ""] = 1,
        n_candidates: int = 6,
        n_rounds: int = 5,
    ):
        self.n_candidates = n_candidates
        self.n_rounds = n_rounds
        self.mask_operator = mask_operator
        self.coordinate_grid = coordinate_grid
        self.base_res = jnp.asarray(base_res)
        self.base_angles = jnp.rad2deg(_grid_s1(resol=base_res))
        self.base_indices = jnp.arange(len(self.base_angles))

    def step(self, losses, curr_ind, curr_res):
        next_ind, next_angles = _get_best_neighbors(
            losses, curr_ind, n_candidates=self.n_candidates, curr_res=curr_res
        )
        return next_ind, next_angles, losses

    def search(self, target_image, ref_image):
        losses = _loss_fn(
            self.base_angles,
            target_image,
            ref_image,
            self.coordinate_grid,
            self.mask_operator,
        )

        next_ind, next_angles = _get_best_neighbors(
            losses,
            self.base_indices,
            n_candidates=self.n_candidates,
            curr_res=self.base_res,
        )
        curr_res = self.base_res + 1
        for i in range(self.n_rounds):
            losses = _loss_fn(
                next_angles,
                target_image,
                ref_image,
                self.coordinate_grid,
                self.mask_operator,
            )

            next_ind, next_angles, losses = self.step(losses, next_ind, curr_res)
            curr_res += 1

        losses = _loss_fn(
            next_angles,
            target_image,
            ref_image,
            self.coordinate_grid,
            self.mask_operator,
        )
        best_angle = next_angles[losses.argmax()]
        return best_angle


@eqx.filter_jit
@eqx.filter_vmap(in_axes=(0, None, None))
@eqx.filter_vmap(in_axes=(None, 0, None))
def search_for_best_angle(
    target_image: Float[Array, " y_dim x_dim"],
    ref_image: Float[Array, " y_dim x_dim"],
    angle_grid_search: AngleGridSearch,
):
    return angle_grid_search.search(target_image, ref_image)



def _grid_s1(resol: int |Int[Array, ""]) -> Float[Array, " n_angles"]:
    Npix = 6 * 2**resol
    dt = 2 * jnp.pi / Npix
    grid = jnp.arange(Npix) * dt + dt / 2
    return grid


def _get_neight_at_next_res(
    curr_ind: Int[Array, " n_ind"], curr_res: Int[Array, ""]
) -> tuple[Int[Array, " n_ind 2"], Float[Array, " n_ind 2"]]:
    n_angles = 6 * 2 ** (curr_res + 1)
    angles_per_bin = 2 * jnp.pi / n_angles

    next_ind = jnp.stack((curr_ind * 2, curr_ind * 2 + 1), axis=1)
    next_ind = jnp.where(next_ind < 0, next_ind + n_angles, next_ind)
    next_angles = next_ind * angles_per_bin + angles_per_bin / 2

    return next_ind, jnp.rad2deg(next_angles)


def _get_best_neighbors(
    losses: Float[Array, " n_angles"],
    angle_indices: Int[Array, " n_angles"],
    n_candidates: int,
    curr_res: Int[Array, ""],
) -> tuple[Int[Array, " n_neighs"], Float[Array, " n_neighs"]]:
    _, top_k_ind = jax.lax.top_k(losses, n_candidates)
    best_indices = angle_indices[top_k_ind]
    next_indices, next_angles = _get_neight_at_next_res(best_indices, curr_res)
    return next_indices.flatten(), next_angles.flatten()


@eqx.filter_vmap(in_axes=(0, None, None, None, None))
def _loss_fn(
    angle: Float[Array, ""],
    image1: Float[Array, " y_dim x_dim"],
    image2: Float[Array, " y_dim x_dim"],
    coordinate_grid: Float[Array, " y_dim x_dim"],
    mask_operator: MaskOperator,
) -> Float[Array, ""]:
    rotation_op = Rotate(angle, coordinate_grid, image2.dtype, order=0)
    image2_rot = mask_operator(rotation_op.mv(image2))
    image1_masked = mask_operator(image1)
    # image1_rot = mask_operator.apply_to_real_image(cxim.ifftn(image1_rot_fft).real)
    # image2 = mask_operator.apply_to_real_image(cxim.ifftn(image2).real)

    # crosscorr = image1_rot_fft * jnp.conj(image2)
    # num = jnp.abs((cxim.ifftn(crosscorr))).max()
    # denom = jnp.sqrt(
    #     jnp.sum(jnp.abs(image1_rot_fft) ** 2) * jnp.sum(jnp.abs(image2) ** 2)
    # )

    # return num / denom

    num = jnp.abs(jnp.sum(image1_masked * image2_rot))
    denom = jnp.linalg.norm(image1_masked) * jnp.linalg.norm(image2_rot)
    return num / denom
