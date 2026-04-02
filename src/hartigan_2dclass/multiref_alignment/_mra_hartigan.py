from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from cryojax.coordinates import make_coordinate_grid
from cryojax.jax_util import filter_bmap
from jaxtyping import Array, Float, Int, PRNGKeyArray
from tqdm import tqdm

from ._averaging import MRAAveraging
from ._base_classes import AbstractMRA, BaseClusterAssigner
from ._grid_search import AngleGridSearch, search_for_best_angle
from ._init_strategies import kmeans_plusplus_init
from ._jax_util import (
    _compute_adj_mv,
)
from ._mask import MaskOperator
from ._mra_lloyd import LloydClusterAssigner
from ._rotation_op import Rotate


class HartiganClusterAssigner(BaseClusterAssigner):
    """Class for assigning clusters in K-means clustering using Hartigan's algorithm."""

    coordinate_grid: Float[Array, "y_dim x_dim 2"]
    mask_operator: MaskOperator

    def __call__(
        self,
        images: Float[Array, "n_images y_dim x_dim"],
        angles: Float[Array, "n_images n_centroids"],
        centroids: Float[Array, "n_centroids y_dim x_dim"],
        accum_denom_weights: Float[Array, "n_centroids y_dim x_dim"],
        curr_assignments: Int[Array, " n_images"],
        *,
        n_images_in_parallel: int = 1,
    ) -> Int[Array, " n_images"]:
        return _compute_assignments_bhartigan(
            images,
            angles,
            centroids,
            accum_denom_weights,
            curr_assignments,
            centroids.shape[0],
            self.coordinate_grid,
            self.mask_operator,
            n_images_in_parallel=n_images_in_parallel,
        )


class HartiganMRA(AbstractMRA):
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
        # Load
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
        hart_assigner = HartiganClusterAssigner(
            coordinate_grid=coordinate_grid,
            mask_operator=mask_operator,
        )
        kmeans_center = MRAAveraging(
            n_clusters=self.n_clusters,
            coordinate_grid=coordinate_grid,
            mask_operator=mask_operator,
        )

        # initial_centroids = jr.choice(
        #     key_init, images_subset, (self.n_clusters,), replace=False
        # )

        # initial_centroids = compute_random_initial_classes(
        #     key_init,
        #     images_subset,
        #     self.n_clusters,
        #     kmeans_center,
        #     n_images_in_parallel=n_images_in_parallel,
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

        centers, assignments, n_iters = run_mra_hartigan_kmeans(
            images_subset,
            angles,
            initial_centroids,
            lloyd_assigner,
            hart_assigner,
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


#### Assignment utils ####
def _compute_hartigan_score_single(
    image,
    angle,
    centroid,
    centroid_idx,
    cluster_population,
    assignment,
    accum_denom_weights,
    coordinate_grid,
    mask_operator,
):
    sign = jax.lax.cond(
        centroid_idx != assignment,
        lambda _: 1.0,
        lambda _: -1.0,
        operand=None,
    )
    adj_ctf2 = _compute_adj_mv(angle, jnp.ones_like(image), coordinate_grid)

    # Instantiate rotation operator to avoid recompiling multiple times
    rotation_op = Rotate(angle, coordinate_grid, dtype=image.dtype)

    # perturbation = rotation_op.adj_mv(mask_operator(image)) - adj_ctf2 * centroid
    perturbation = mask_operator(rotation_op.adj_mv(image)) - adj_ctf2 * centroid
    perturbation_den = accum_denom_weights + sign * adj_ctf2
    perturbation = jnp.where(
        jnp.isclose(jnp.abs(perturbation_den), 0.0),
        0.0,
        perturbation / perturbation_den,
    )
    perturbed_centroid = centroid + sign * perturbation

    perturbation_norm = jnp.sum(
        jnp.abs(jnp.sqrt(accum_denom_weights) * (perturbed_centroid - centroid)) ** 2,
        axis=(-2, -1),
    )

    distance_to_perturbed = jnp.sum(
        jnp.abs(image - mask_operator(rotation_op.mv(perturbed_centroid))) ** 2,
        axis=(-2, -1),
    )

    # distance_to_perturbed = jnp.sum(
    #     jnp.abs(image - rotation_op.mv(perturbed_centroid)) ** 2,
    #     axis=(-2, -1),
    # )

    hartigan_score = distance_to_perturbed + sign * perturbation_norm
    return hartigan_score


@eqx.filter_vmap(in_axes=(None, 0, 0, 0, 0, None, 0, None, None))
def _compute_online_hartigan_score(
    image,
    angle,
    centroid,
    centroid_idx,
    cluster_population,
    assignment,
    accum_denom_weights,
    coordinate_grid,
    mask_operator,
):
    return jax.lax.cond(
        jnp.logical_and(centroid_idx == assignment, cluster_population <= 1),
        lambda _: -1.0,
        lambda _: _compute_hartigan_score_single(
            image,
            angle,
            centroid,
            centroid_idx,
            cluster_population,
            assignment,
            accum_denom_weights,
            coordinate_grid,
            mask_operator,
        ),
        operand=None,
    )


#
#
##### Batched Hartigan
#
#
@eqx.filter_vmap(in_axes=(0, 0, None, None, None, 0, None, None, None))
@eqx.filter_vmap(in_axes=(None, 0, 0, 0, 0, None, 0, None, None))
def _compute_hartigan_score(
    image,
    angle,
    centroid,
    centroid_idx,
    cluster_population,
    assignment,
    accum_denom_weights,
    coordinate_grid,
    mask_operator,
):
    return jax.lax.cond(
        jnp.logical_and(centroid_idx == assignment, cluster_population <= 1),
        lambda _: -1.0,
        lambda _: _compute_hartigan_score_single(
            image,
            angle,
            centroid,
            centroid_idx,
            cluster_population,
            assignment,
            accum_denom_weights,
            coordinate_grid,
            mask_operator,
        ),
        operand=None,
    )


@eqx.filter_jit
def _compute_assignments_bhartigan(
    images,
    angles,
    centroids,
    accum_denom_weights2,
    assignments,
    n_clusters,
    coordinate_grid,
    mask_operator,
    n_images_in_parallel,
):
    cluster_population = jnp.bincount(assignments, length=n_clusters)
    scores = filter_bmap(
        lambda x: _compute_hartigan_score(
            x[0],
            x[1],
            centroids,
            jnp.arange(n_clusters),
            cluster_population,
            x[2],
            accum_denom_weights2,
            coordinate_grid,
            mask_operator,
        ),
        xs=(images, angles, assignments),
        batch_size=n_images_in_parallel,
    )
    return jnp.argmin(scores, axis=1)


# ################# Clustering Algorithms ########################


def run_mra_hartigan_kmeans(
    images: Float[Array, "n_images y_dim x_dim"],
    angles: Float[Array, "n_images n_centroids"],
    initial_centroids: Float[Array, "n_centroids y_dim x_dim"],
    lloyd_assigner: LloydClusterAssigner,
    hart_assigner: HartiganClusterAssigner,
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
    old_old_assignments = assignments.copy()
    n_iters = 0

    for i in tqdm(range(max_iters)):
        n_iters += 1
        centroids, accum_denom_weights = kmeans_center(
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

        assignments = hart_assigner(
            images,
            angles,
            centroids,
            accum_denom_weights,
            assignments,
            n_images_in_parallel=n_images_in_parallel,
        )

        if jnp.all(assignments == old_assignments):
            break
        if i > 1 and jnp.all(assignments == old_old_assignments):
            break
        old_old_assignments = old_assignments.copy()
        old_assignments = assignments.copy()
    return centroids, assignments, n_iters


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
