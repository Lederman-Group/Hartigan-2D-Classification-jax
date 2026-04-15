import equinox as eqx
from jaxtyping import Array, Complex, Float

from hartigan_2dclass.grid_search import (
    FourierSpaceHierarchicalAngleSearch,
)


@eqx.filter_jit
@eqx.filter_vmap(in_axes=(0, 0, None, None))
@eqx.filter_vmap(in_axes=(None, None, 0, None))
def vmaped_angle_search_with_ctf(
    exp_image: Float[Array, " y_dim x_dim"] | Complex[Array, " y_dim x_dim"],
    ctf: Float[Array, " y_dim x_dim"],
    class_average: Float[Array, " y_dim x_dim"] | Complex[Array, " y_dim x_dim"],
    angle_grid_search: FourierSpaceHierarchicalAngleSearch,
) -> Float[Array, ""]:
    return angle_grid_search.search(exp_image, class_average, ctf)
