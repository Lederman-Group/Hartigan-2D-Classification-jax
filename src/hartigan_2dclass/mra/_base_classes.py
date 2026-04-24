import equinox as eqx
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Float, Int, PRNGKeyArray

from hartigan_2dclass.grid_search import RealSpaceHierarchicalAngleSearch
from hartigan_2dclass.operators import RealMask


class BaseClusterAssigner(eqx.Module):
    """Base class for cluster assignment in K-means clustering."""

    coordinate_grid: eqx.AbstractVar[Float[Array, "y_dim x_dim 2"]]
    mask_operator: eqx.AbstractVar[RealMask]


class AbstractMRA(eqx.Module):
    max_iters: eqx.AbstractVar[int]
    batch_size_per_class: eqx.AbstractVar[int]
    n_clusters: eqx.AbstractVar[int]
    angle_grid_search: RealSpaceHierarchicalAngleSearch

    def fit(
        self,
        key: PRNGKeyArray,
        images: Float[Array, "n_images y_dim x_dim"],
        mask_operator: RealMask,
        image_config: BasicImageConfig,
        *,
        n_images_in_parallel: int = 1,
        n_classes_in_parallel: int = 1,
        n_angles_in_parallel: int = 1,
        n_shifts_in_parallel: int = 1,
    ) -> tuple[
        Float[Array, "n_classes y_dim x_dim"],
        Int[Array, " n_images"],
        Float[Array, "n_images n_classes"],
        Float[Array, "n_images n_classes 2"],
        int,
    ]:
        raise NotImplementedError
