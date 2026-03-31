import equinox as eqx
import jax
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from jaxtyping import Array, Float, Int

from ._jax_util import (
    _compute_adj_mv,
    _compute_mv,
)
from ._mask import MaskOperator
from ._rotation_op import Rotate


class BaseClusterAssigner(eqx.Module):
    """Base class for cluster assignment in K-means clustering."""

    coordinate_grid: eqx.AbstractVar[Float[Array, "y_dim x_dim 2"]]
    mask_operator: eqx.AbstractVar[MaskOperator]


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


class bHartiganClusterAssigner(BaseClusterAssigner):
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


#### Lloyd Utils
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


#### Hartigan Utils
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


##### Batched Hartigan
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
