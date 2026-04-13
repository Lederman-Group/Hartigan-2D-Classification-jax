from typing import Literal

import cryojax.ndimage as cxim
import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Float, Int, PRNGKeyArray
from tqdm import tqdm

from hartigan_2dclass.grid_search import (
    RealSpaceHierarchicalAngleSearch,
    vmaped_angle_search,
)
from hartigan_2dclass.operators import LowpassFilter, RealMask

from ._averaging import MRAAveraging
from ._base_classes import AbstractMRA, BaseClusterAssigner
from ._init_strategies import kmeans_plusplus_init, random_partition_init
from ._jax_util import (
    _compute_mv,
)


class LloydClusterAssigner(BaseClusterAssigner):
    """Class for assigning clusters in K-means clustering using Lloyd's algorithm."""

    coordinate_grid: Float[Array, "y_dim x_dim 2"]
    mask_operator: RealMask

    def __call__(
        self,
        images: Float[Array, "n_images y_dim x_dim"],
        angles: Float[Array, "n_images n_classes"],
        class_averages_as_array: Float[Array, "n_classes y_dim x_dim"],
        *,
        n_images_in_parallel: int = 1,
    ) -> Int[Array, " n_images"]:
        return _compute_lloyd_assignments(
            images,
            angles,
            class_averages_as_array,
            self.coordinate_grid,
            self.mask_operator,
            n_images_in_parallel=n_images_in_parallel,
        )


class LloydMRA(AbstractMRA):
    max_iters: int
    batch_size_per_class: int
    n_clusters: int
    angle_grid_search: RealSpaceHierarchicalAngleSearch

    def __init__(
        self,
        max_iters: int,
        batch_size_per_class: int,
        n_clusters: int,
        angle_grid_search: RealSpaceHierarchicalAngleSearch,
    ):
        self.max_iters = max_iters
        self.batch_size_per_class = batch_size_per_class
        self.n_clusters = n_clusters
        self.angle_grid_search = angle_grid_search

    def fit(
        self,
        key: PRNGKeyArray,
        images: Float[Array, "n_images y_dim x_dim"],
        mask_operator: RealMask,
        image_config: BasicImageConfig,
        init_method: Literal["kmeans++", "random", "random partition"],
        *,
        n_images_in_parallel: int = 1,
    ):
        key_data, key_init = jr.split(key)
        coordinate_grid = image_config.get_coordinate_grid(physical=False)

        subset_size = self.n_clusters * self.batch_size_per_class
        if subset_size < images.shape[0]:
            images_subset = jr.choice(
                key_data,
                images,
                (subset_size,),
                replace=False,
            )
        else:
            images_subset = images

        lloyd_assigner = LloydClusterAssigner(
            coordinate_grid=coordinate_grid,
            mask_operator=mask_operator,
        )
        kmeans_averaging = MRAAveraging(
            n_clusters=self.n_clusters,
            coordinate_grid=coordinate_grid,
        )

        if init_method == "kmeans++":
            initial_class_avgs = kmeans_plusplus_init(
                images_subset,
                self.n_clusters,
                key_init,
                self.angle_grid_search,
                coordinate_grid=coordinate_grid,
                n_images_in_parallel=n_images_in_parallel,
            )
        elif init_method == "random":
            initial_class_avgs = jr.choice(
                key_init, images_subset, (self.n_clusters,), replace=False
            )
        elif init_method == "random partition":
            initial_class_avgs = random_partition_init(
                key_init,
                images_subset,
                self.n_clusters,
                kmeans_averager=kmeans_averaging,
                n_images_in_parallel=n_images_in_parallel,
            ).get(mask_operator)
            lp_filter = LowpassFilter(
                image_config.get_frequency_grid(physical=True),
                frequency_cutoff=1 / 60,  # 60A resolution cutoff
                grid_spacing=image_config.pixel_size,
            )
            filter_fn = eqx.filter_vmap(
                lambda x: cxim.irfftn(lp_filter(cxim.rfftn(x))), in_axes=0
            )
            initial_class_avgs = filter_fn(initial_class_avgs)

        else:
            raise ValueError(f"Invalid init_method: {init_method}")

        angles = filter_bmap(
            lambda x: vmaped_angle_search(x, initial_class_avgs, self.angle_grid_search),
            xs=images_subset,
            batch_size=n_images_in_parallel,
        )
        # n_clusters = initial_class_avgs.shape[0]
        # angles = jnp.zeros((images_subset.shape[0], n_clusters))

        centers, _, n_iters = _run_mra_lloyd_kmeans(
            images_subset,
            angles,
            initial_class_avgs,
            lloyd_assigner,
            kmeans_averaging,
            max_iters=self.max_iters,
            angle_grid_search=self.angle_grid_search,
            n_images_in_parallel=n_images_in_parallel,
        )

        centers, assignments = _compute_final_classes(
            images,
            centers,
            lloyd_assigner,
            kmeans_averaging,
            angle_grid_search=self.angle_grid_search,
            n_images_in_parallel=n_images_in_parallel,
        )

        return centers, assignments, n_iters


def _run_mra_lloyd_kmeans(
    images: Float[Array, "n_images y_dim x_dim"],
    angles: Float[Array, "n_images n_classes"],
    initial_class_avgs: Float[Array, "n_classes y_dim x_dim"],
    lloyd_assigner: LloydClusterAssigner,
    kmeans_averaging: MRAAveraging,
    angle_grid_search: RealSpaceHierarchicalAngleSearch,
    max_iters: int,
    n_images_in_parallel: int,
) -> tuple[Float[Array, "n_classes y_dim x_dim"], Int[Array, " n_images"], int]:
    class_avgs_as_array = initial_class_avgs.copy()
    # class_avgs = lloyd_assigner.mask_operator(class_avgs)

    assignments = lloyd_assigner(
        images,
        angles,
        class_avgs_as_array,
        n_images_in_parallel=n_images_in_parallel,
    )
    old_assignments = assignments.copy()
    n_iters = 0

    for _ in tqdm(range(max_iters)):
        n_iters += 1
        class_avgs_as_array = kmeans_averaging(
            images,
            angles,
            assignments,
            n_images_in_parallel=n_images_in_parallel,
        ).get(lloyd_assigner.mask_operator)

        angles = filter_bmap(
            lambda x: vmaped_angle_search(x, class_avgs_as_array, angle_grid_search),
            xs=images,
            batch_size=n_images_in_parallel,
        )

        assignments = lloyd_assigner(
            images,
            angles,
            class_avgs_as_array,
            n_images_in_parallel=n_images_in_parallel,
        )

        if jnp.all(assignments == old_assignments):
            break
        old_assignments = assignments.copy()
    return class_avgs_as_array, assignments, n_iters


############# Assignment
@eqx.filter_jit
def _compute_lloyd_assignments(
    images: Float[Array, "n_images y_dim x_dim"],
    angles: Float[Array, "n_images n_classes"],
    class_avgs: Float[Array, "n_classes y_dim x_dim"],
    coordinate_grid: Float[Array, "y_dim x_dim 2"],
    mask_operator: RealMask,
    n_images_in_parallel: int,
):
    @eqx.filter_vmap(in_axes=(0, 0, None))
    @eqx.filter_vmap(in_axes=(None, 0, 0))
    def _compute_distance(image, angle, centroid):
        rotated_centroid = mask_operator(_compute_mv(angle, centroid, coordinate_grid))
        return jnp.sum((image - rotated_centroid) ** 2)

        # num = jnp.abs(jnp.sum(image * rotated_centroid))
        # denom = jnp.linalg.norm(image) * jnp.linalg.norm(rotated_centroid)
        # return 1 - num / denom

    distances = filter_bmap(
        lambda x: _compute_distance(x[0], x[1], class_avgs),
        xs=(images, angles),
        batch_size=n_images_in_parallel,
    )
    return jnp.argmin(distances, axis=1)


### Probably move to another module
def _compute_final_classes(
    images: Float[Array, "n_images y_dim x_dim"],
    class_averages_as_array: Float[Array, "n_classes y_dim x_dim"],
    lloyd_assigner: LloydClusterAssigner,
    kmeans_averaging: MRAAveraging,
    angle_grid_search: RealSpaceHierarchicalAngleSearch,
    n_images_in_parallel: int,
):
    angles = filter_bmap(
        lambda x: vmaped_angle_search(x, class_averages_as_array, angle_grid_search),
        xs=images,
        batch_size=n_images_in_parallel,
    )
    # n_clusters = class_averages_as_array.shape[0]
    # angles = jnp.zeros((images.shape[0], n_clusters))

    assignments = lloyd_assigner(
        images,
        angles,
        class_averages_as_array,
        n_images_in_parallel=n_images_in_parallel,
    )

    class_averages = kmeans_averaging(
        images,
        angles,
        assignments,
        n_images_in_parallel=n_images_in_parallel,
    ).get(lloyd_assigner.mask_operator)

    return class_averages, assignments
