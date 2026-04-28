import equinox as eqx
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Float, Int, PRNGKeyArray

from hartigan_2dclass.grid_search import RealSpaceHierarchicalSE3Search
from hartigan_2dclass.operators import RealMask


class BaseClusterAssigner(eqx.Module):
    """Base class for cluster assignment in K-means clustering."""

    coordinate_grid: eqx.AbstractVar[Float[Array, "y_dim x_dim 2"]]
    mask_operator: eqx.AbstractVar[RealMask]


class MRASolution(eqx.Module):
    """Data class to hold the solution of MRA clustering."""

    class_averages: Float[Array, "n_classes y_dim x_dim"]
    assignments: Int[Array, " n_images"]
    angles: Float[Array, "n_images n_classes"]
    shifts: Float[Array, "n_images n_classes 2"]
    n_iters: Int[Array, ""]


class AbstractMRA(eqx.Module):
    max_iters: eqx.AbstractVar[int]
    batch_size_per_class: eqx.AbstractVar[int]
    n_clusters: eqx.AbstractVar[int]
    se3_grid_search: RealSpaceHierarchicalSE3Search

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
    ) -> MRASolution:
        raise NotImplementedError
