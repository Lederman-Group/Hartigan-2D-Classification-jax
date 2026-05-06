import equinox as eqx
from jaxtyping import Array, Complex, Float

from ._base_grid_search import AbstractGridSearch
from ._hierarchical_shift_search import HierarchicalShiftSearch


@eqx.filter_jit
@eqx.filter_vmap(in_axes=(0, None, None))
@eqx.filter_vmap(in_axes=(None, 0, None))
def vmaped_angle_search(
    target_image: Float[Array, " y_dim x_dim"] | Complex[Array, " y_dim x_dim"],
    ref_image: Float[Array, " y_dim x_dim"] | Complex[Array, " y_dim x_dim"],
    angle_grid_search: AbstractGridSearch,
) -> Float[Array, ""]:
    return angle_grid_search.search(target_image, ref_image)


@eqx.filter_jit
@eqx.filter_vmap(in_axes=(0, None, None))
def vmaped_shift_search(
    image: Float[Array, " y_dim x_dim"],
    template: Float[Array, " y_dim x_dim"],
    shift_search: HierarchicalShiftSearch,
) -> Float[Array, "2"]:
    """Vectorised shift search over a batch of images against one template."""
    return shift_search.search(image, template)[0]
