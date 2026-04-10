import equinox as eqx
from jaxtyping import Array, Float, Complex

from ._base_grid_search import AbstractGridSearch


@eqx.filter_jit
@eqx.filter_vmap(in_axes=(0, None, None))
@eqx.filter_vmap(in_axes=(None, 0, None))
def vmaped_angle_search(
    target_image: Float[Array, " y_dim x_dim"] | Complex[Array, " y_dim x_dim"],
    ref_image: Float[Array, " y_dim x_dim"] | Complex[Array, " y_dim x_dim"],
    angle_grid_search: AbstractGridSearch,
) -> Float[Array, ""]:
    return angle_grid_search.search(target_image, ref_image)
