from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from cryojax.coordinates import make_coordinate_grid
from cryojax.jax_util import filter_bmap
from jaxtyping import Array, Float, Int, PRNGKeyArray
from tqdm import tqdm

from ._base_classes import AbstractMRA, BaseClusterAssigner
from ._grid_search import AngleGridSearch, search_for_best_angle
from ._init_strategies import kmeans_plusplus_init
from ._mask import MaskOperator
from ._mra_hartigan_online import _safe_divide, OnlineHartiganAveraging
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
        lhs_centroids: Float[Array, "n_centroids y_dim x_dim"],
        rhs_centroids: Float[Array, "n_centroids y_dim x_dim"],
        curr_assignments: Int[Array, " n_images"],
        *,
        n_images_in_parallel: int = 1,
    ) -> Int[Array, " n_images"]:
        return _compute_assignments_bhartigan(
            images,
            angles,
            lhs_centroids,
            rhs_centroids,
            curr_assignments,
            lhs_centroids.shape[0],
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
        hart_assigner = HartiganClusterAssigner(
            coordinate_grid=coordinate_grid,
            mask_operator=mask_operator,
        )
        # kmeans_averaging = MRAAveraging(
        #     n_clusters=self.n_clusters,
        #     coordinate_grid=coordinate_grid,
        #     mask_operator=mask_operator,
        # )
        kmeans_averaging = OnlineHartiganAveraging(
            n_clusters=self.n_clusters,
            coordinate_grid=coordinate_grid,
            # mask_operator=mask_operator,
        )

        if init_method == "kmeans++":
            initial_centroids = kmeans_plusplus_init(
                images_subset,
                self.n_clusters,
                key_init,
                self.angle_grid_search,
                coordinate_grid=coordinate_grid,
                n_images_in_parallel=n_images_in_parallel,
            )
        elif init_method == "random":
            initial_centroids = jr.choice(
                key_init, images_subset, (self.n_clusters,), replace=False
            )
        elif init_method == "random partition":
            random_assignments = jr.randint(
                key_init, (images_subset.shape[0],), 0, self.n_clusters
            )
            lhs, rhs = kmeans_averaging(
                images_subset,
                jnp.zeros((images_subset.shape[0], self.n_clusters)),
                random_assignments,
                n_images_in_parallel=n_images_in_parallel,
            )
            initial_centroids = mask_operator(_safe_divide(rhs, lhs))
        else:
            raise ValueError(f"Invalid init_method: {init_method}")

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
            kmeans_averaging,
            mask_operator=mask_operator,
            angle_grid_search=self.angle_grid_search,
            max_iters=self.max_iters,
            n_images_in_parallel=n_images_in_parallel,
        )

        centers, assignments = _compute_final_classes(
            images,
            centers,
            assignments,
            lloyd_assigner,
            kmeans_averaging,
            mask_operator=mask_operator,
            max_iters=self.max_iters,
            angle_grid_search=self.angle_grid_search,
            n_images_in_parallel=n_images_in_parallel,
        )

        return centers, assignments, n_iters


#### Assignment utils ####
def _compute_hartigan_score_single(
    image,
    angle,
    lhs_centroid,
    rhs_centroid,
    centroid_idx,
    assignment,
    coordinate_grid,
    mask_operator,
):
    sign = jax.lax.cond(
        centroid_idx != assignment,
        lambda _: 1.0,
        lambda _: -1.0,
        operand=None,
    )
    rotation_op = Rotate(angle, coordinate_grid, dtype=image.dtype)
    adj_op_eval = rotation_op.adj_mv(jnp.ones_like(image))

    centroid = mask_operator(_safe_divide(rhs_centroid, lhs_centroid))

    lhs_pert_centroid = lhs_centroid + sign * adj_op_eval
    rhs_pert_centroid = rhs_centroid + sign * rotation_op.adj_mv(image)
    pert_centroid = mask_operator(
        _safe_divide(
            rhs_pert_centroid,
            lhs_pert_centroid,
        )
    )

    perturbation_norm = jnp.sum(
        jnp.abs(jnp.sqrt(lhs_centroid) * (centroid - pert_centroid)) ** 2,
        axis=(-2, -1),
    )

    distance_to_perturbed = jnp.sum(
        jnp.abs(image - mask_operator(rotation_op.mv(pert_centroid))) ** 2,
        axis=(-2, -1),
    )

    hartigan_score = distance_to_perturbed + sign * perturbation_norm

    return hartigan_score
    # adj_ctf2 = _compute_adj_mv(angle, jnp.ones_like(image), coordinate_grid)

    # # Instantiate rotation operator to avoid recompiling multiple times
    # rotation_op = Rotate(angle, coordinate_grid, dtype=image.dtype)

    # centroid = mask_operator(_safe_divide(rhs_centroid, lhs_centroid))
    # # perturbation = rotation_op.adj_mv(mask_operator(image)) - adj_ctf2 * centroid
    # perturbation = mask_operator(rotation_op.adj_mv(image)) - adj_ctf2 * centroid
    # perturbation_den = lhs_centroid + sign * adj_ctf2
    # perturbation = jnp.where(
    #     jnp.isclose(jnp.abs(perturbation_den), 0.0),
    #     0.0,
    #     perturbation / perturbation_den,
    # )
    # perturbed_centroid = centroid + sign * perturbation

    # perturbation_norm = jnp.sum(
    #     jnp.abs(jnp.sqrt(lhs_centroid) * (perturbed_centroid - centroid)) ** 2,
    #     axis=(-2, -1),
    # )

    # distance_to_perturbed = jnp.sum(
    #     jnp.abs(image - mask_operator(rotation_op.mv(perturbed_centroid))) ** 2,
    #     axis=(-2, -1),
    # )

    # # distance_to_perturbed = jnp.sum(
    # #     jnp.abs(image - rotation_op.mv(perturbed_centroid)) ** 2,
    # #     axis=(-2, -1),
    # # )

    # hartigan_score = distance_to_perturbed + sign * perturbation_norm
    # return hartigan_score


@eqx.filter_vmap(in_axes=(None, 0, 0, 0, 0, None, 0, None, None))
def _compute_online_hartigan_score(
    image,
    angle,
    rhs_centroid,
    lhs_centroid,
    centroid_idx,
    cluster_population,
    assignment,
    coordinate_grid,
    mask_operator,
):
    return jax.lax.cond(
        jnp.logical_and(centroid_idx == assignment, cluster_population <= 1),
        lambda _: -1.0,
        lambda _: _compute_hartigan_score_single(
            image,
            angle,
            rhs_centroid,
            lhs_centroid,
            centroid_idx,
            assignment,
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
@eqx.filter_vmap(in_axes=(0, 0, None, None, None, None, 0, None, None))
@eqx.filter_vmap(in_axes=(None, 0, 0, 0, 0, 0, None, None, None))
def _compute_hartigan_score(
    image,
    angle,
    lhs_centroid,
    rhs_centroid,
    centroid_idx,
    cluster_population,
    assignment,
    coordinate_grid,
    mask_operator,
):
    return jax.lax.cond(
        jnp.logical_and(centroid_idx == assignment, cluster_population <= 1),
        lambda _: -1.0,
        lambda _: _compute_hartigan_score_single(
            image,
            angle,
            lhs_centroid,
            rhs_centroid,
            centroid_idx,
            assignment,
            coordinate_grid,
            mask_operator,
        ),
        operand=None,
    )


@eqx.filter_jit
def _compute_assignments_bhartigan(
    images,
    angles,
    lhs_centroids,
    rhs_centroids,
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
            lhs_centroids,
            rhs_centroids,
            jnp.arange(n_clusters),
            cluster_population,
            x[2],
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
    kmeans_averaging,  #: MRAAveraging,
    mask_operator: MaskOperator,
    angle_grid_search,
    max_iters=100,
    *,
    n_images_in_parallel=1,
) -> tuple[Float[Array, "n_centroids y_dim x_dim"], Int[Array, " n_images"], int]:
    centroids = initial_centroids.copy()
    # centroids = kmeans_averaging.mask_operator(centroids)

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
        lhs_centroids, rhs_centroids = kmeans_averaging(
            images,
            angles,
            assignments,
            n_images_in_parallel=n_images_in_parallel,
        )
        centroids = mask_operator(_safe_divide(rhs_centroids, lhs_centroids))

        angles = filter_bmap(
            lambda x: search_for_best_angle(x, centroids, angle_grid_search),
            xs=images,
            batch_size=n_images_in_parallel,
        )

        assignments = hart_assigner(
            images,
            angles,
            lhs_centroids,
            rhs_centroids,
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
    kmeans_averaging,  #: MRAAveraging,
    mask_operator: MaskOperator,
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

    lhs_centroids, rhs_centroids = kmeans_averaging(
        images,
        angles,
        assignments,
        n_images_in_parallel=n_images_in_parallel,
    )

    centroids = mask_operator(_safe_divide(rhs_centroids, lhs_centroids))

    return centroids, assignments
