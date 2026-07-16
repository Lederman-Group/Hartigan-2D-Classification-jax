import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int


def _grid_s1(resol: int | Int[Array, ""]) -> Float[Array, " n_angles"]:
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
    correlations: Float[Array, " n_angles"],
    angle_indices: Int[Array, " n_angles"],
    n_candidates: int,
    curr_res: Int[Array, ""],
) -> tuple[Int[Array, " n_neighs"], Float[Array, " n_neighs"]]:
    _, top_k_ind = jax.lax.top_k(correlations, n_candidates)
    best_indices = angle_indices[top_k_ind]
    next_indices, next_angles = _get_neight_at_next_res(best_indices, curr_res)
    return next_indices.flatten(), next_angles.flatten()
