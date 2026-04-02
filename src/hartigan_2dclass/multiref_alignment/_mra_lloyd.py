import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from cryojax.jax_util import filter_bmap
from cryojax.coordinates import make_coordinate_grid
from jaxtyping import Array, Float, Int, PRNGKeyArray
from tqdm import tqdm
from typing import Literal

from ._jax_util import (
    _compute_adj_mv,
    _compute_mv,
)
from ._mask import MaskOperator
from ._rotation_op import Rotate
from ._base_classes import BaseClusterAssigner, AbstractMRA
from ._averaging import MRAAveraging

from ._init_strategies import kmeans_plusplus_init
from ._grid_search import AngleGridSearch, search_for_best_angle

class LloydClusterAssigner(BaseClusterAssigner):
    """Class for assigning clusters in K-means clustering using Lloyd's algorithm."""

    coordinate_grid: Float[Array, "y_dim x_dim 2"]
    mask_operator: MaskOperator

    def __call__(
        self,
        images: Float[Array, "n_images y_dim x_dim"],
        angles: Float[Array, "n_images n_centroids"],
        centroids: Float[Array, "n_centroids y_dim x_dim"],
        *,
        n_images_in_parallel: int = 1,
    ) -> Int[Array, " n_images"]:
        return _compute_lloyd_assignments(
            images,
            angles,
            centroids,
            self.coordinate_grid,
            self.mask_operator,
            n_images_in_parallel=n_images_in_parallel,
        )

class LloydMRA(AbstractMRA):
    max_iters: int
    batch_size_per_class: int
    n_clusters: int
    angle_grid_search: AngleGridSearch

    def __init__(
        self,
        max_iters: int,
        batch_size_per_class: int,
        n_clusters: int,
        angle_grid_search: AngleGridSearch,
    ):
        self.max_iters = max_iters
        self.batch_size_per_class = batch_size_per_class
        self.n_clusters = n_clusters
        self.angle_grid_search = angle_grid_search

    def fit(
        self,
        key: PRNGKeyArray,
        images: Float[Array, "n_images y_dim x_dim"],
        mask_operator: MaskOperator,
        init_method: Literal["kmeans++", "random", "random partition"],
        *,
        n_images_in_parallel: int = 1,
    ):
        key_data, key_init = jr.split(key)
        coordinate_grid = make_coordinate_grid(images.shape[-2:], grid_spacing=1.0)

        subset_size = self.n_clusters * self.batch_size_per_class
        if subset_size < images.shape[0]:
            images_subset = jr.choice(
                key_init,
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
        kmeans_center = MRAAveraging(
            n_clusters=self.n_clusters,
            coordinate_grid=coordinate_grid,
            mask_operator=mask_operator,
        )

        # initial_centroids = compute_random_initial_classes(
        #     key_init,
        #     images_subset,
        #     self.n_clusters,
        #     kmeans_center,
        #     n_images_in_parallel=n_images_in_parallel,
        # )

        # initial_centroids = jr.choice(
        #     key_init, images_subset, (self.n_clusters,), replace=False
        # )
        initial_centroids = kmeans_plusplus_init(
            images_subset,
            self.n_clusters,
            key_init,
            self.angle_grid_search,
            coordinate_grid=coordinate_grid,
            n_images_in_parallel=n_images_in_parallel,
        )

        angles = filter_bmap(
            lambda x: search_for_best_angle(x, initial_centroids, self.angle_grid_search),
            xs=images_subset,
            batch_size=n_images_in_parallel,
        )

        centers, assignments, n_iters = run_mra_lloyd_kmeans(
            images_subset,
            angles,
            initial_centroids,
            lloyd_assigner,
            kmeans_center,
            max_iters=self.max_iters,
            angle_grid_search=self.angle_grid_search,
            n_images_in_parallel=n_images_in_parallel,
        )

        centers, assignments = _compute_final_classes(
            images,
            centers,
            assignments,
            lloyd_assigner,
            kmeans_center,
            max_iters=self.max_iters,
            angle_grid_search=self.angle_grid_search,
            n_images_in_parallel=n_images_in_parallel,
        )

        return centers, assignments, n_iters

def run_mra_lloyd_kmeans(
    images: Float[Array, "n_images y_dim x_dim"],
    angles: Float[Array, "n_images n_centroids"],
    initial_centroids: Float[Array, "n_centroids y_dim x_dim"],
    lloyd_assigner: LloydClusterAssigner,
    kmeans_center: MRAAveraging,
    max_iters=100,
    angle_grid_search=None,
    *,
    n_images_in_parallel=1,
) -> tuple[Float[Array, "n_centroids y_dim x_dim"], Int[Array, " n_images"], int]:
    centroids = initial_centroids.copy()
    # centroids = kmeans_center.mask_operator(centroids)

    assignments = lloyd_assigner(
        images,
        angles,
        centroids,
        n_images_in_parallel=n_images_in_parallel,
    )
    old_assignments = assignments.copy()
    n_iters = 0

    for _ in tqdm(range(max_iters)):
        n_iters += 1
        centroids, _ = kmeans_center(
            images,
            angles,
            assignments,
            n_images_in_parallel=n_images_in_parallel,
        )

        if angle_grid_search is not None:
            angles = filter_bmap(
                lambda x: search_for_best_angle(x, centroids, angle_grid_search),
                xs=images,
                batch_size=n_images_in_parallel,
            )

        assignments = lloyd_assigner(
            images,
            angles,
            centroids,
            n_images_in_parallel=n_images_in_parallel,
        )

        if jnp.all(assignments == old_assignments):
            break
        old_assignments = assignments.copy()
    return centroids, assignments, n_iters





############# Assignment
@eqx.filter_jit
def _compute_lloyd_assignments(
    images, angles, centroids, coordinate_grid, mask_operator, n_images_in_parallel=1
):
    @eqx.filter_vmap(in_axes=(0, 0, None))
    @eqx.filter_vmap(in_axes=(None, 0, 0))
    def _compute_distance(image, angle, centroid):
        #diff_image = image - mask_operator(_compute_mv(angle, centroid, coordinate_grid))

        rotated_centroid = mask_operator(_compute_mv(angle, centroid, coordinate_grid))
        num = jnp.abs(jnp.sum(image * rotated_centroid))
        denom = jnp.linalg.norm(image) * jnp.linalg.norm(rotated_centroid)
        return 1 - num / denom

    distances = filter_bmap(
        lambda x: _compute_distance(x[0], x[1], centroids),
        xs=(images, angles),
        batch_size=n_images_in_parallel,
    )
    return jnp.argmin(distances, axis=1)


### Probably move to another module
def _compute_final_classes(
    images,
    centers,
    assignments,
    loyd_assigner: LloydClusterAssigner,
    kmeans_center: MRAAveraging,
    max_iters=100,
    angle_grid_search=None,
    *,
    n_images_in_parallel=1,
):
    angles = filter_bmap(
        lambda x: search_for_best_angle(x, centers, angle_grid_search),
        xs=images,
        batch_size=n_images_in_parallel,
    )

    assignments = loyd_assigner(
        images,
        angles,
        centers,
        n_images_in_parallel=n_images_in_parallel,
    )

    centroids, _ = kmeans_center(
        images,
        angles,
        assignments,
        n_images_in_parallel=n_images_in_parallel,
    )

    return centroids, assignments

