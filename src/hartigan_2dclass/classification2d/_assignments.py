import equinox as eqx
import jax
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from jaxtyping import Array, Complex, Float, Int

from ._jax_util import (
    _compute_adj_mv,
    _compute_mv,
)
from ._mask import MaskOperator
from ._rotation_op import RotateFFT


class BaseClusterAssigner(eqx.Module):
    """Base class for cluster assignment in K-means clustering."""

    frequency_grid: eqx.AbstractVar[Float[Array, "y_dim x_dim 2"]]
    mask_op: eqx.AbstractVar[MaskOperator]


class LloydClusterAssigner(BaseClusterAssigner):
    """Class for assigning clusters in K-means clustering using Lloyd's algorithm."""

    frequency_grid: Float[Array, "y_dim x_dim 2"]
    mask_op: MaskOperator

    def __call__(
        self,
        images_fft: Complex[Array, "n_images y_dim x_dim"],
        angles: Float[Array, "n_images n_centroids"],
        ctfs: Float[Array, "n_images y_dim x_dim"],
        centroids: Complex[Array, "n_centroids y_dim x_dim"],
        *,
        n_images_in_parallel: int = 1,
    ) -> Int[Array, " n_images"]:
        return _compute_lloyd_assignments(
            images_fft,
            angles,
            ctfs,
            centroids,
            self.frequency_grid,
            self.mask_op,
            n_images_in_parallel=n_images_in_parallel,
        )


class HartiganClusterAssigner(BaseClusterAssigner):
    """Class for assigning clusters in K-means clustering using Hartigan's algorithm."""

    frequency_grid: Float[Array, "y_dim x_dim 2"]
    mask_op: MaskOperator

    def __call__(
        self,
        images_fft: Complex[Array, "n_images y_dim x_dim"],
        angles: Float[Array, "n_images n_centroids"],
        ctfs: Float[Array, "n_images y_dim x_dim"],
        centroids: Complex[Array, "n_centroids y_dim x_dim"],
        accum_adj_ctfs2: Float[Array, "n_centroids y_dim x_dim"],
        curr_assignments: Int[Array, " n_images"],
        *,
        n_images_in_parallel: int = 1,
    ) -> Int[Array, " n_images"]:
        return _compute_assignments_hartigan(
            images_fft,
            angles,
            ctfs,
            centroids,
            accum_adj_ctfs2,
            curr_assignments,
            centroids.shape[0],
            self.frequency_grid,
            self.mask_op,
            n_images_in_parallel=n_images_in_parallel,
        )


#### Lloyd Utils
@eqx.filter_jit
def _compute_lloyd_assignments(
    images_fft, angles, ctfs, centroids, frequency_grid, mask_op, n_images_in_parallel=1
):
    @eqx.filter_vmap(in_axes=(0, 0, 0, None))
    @eqx.filter_vmap(in_axes=(None, None, 0, 0))
    def _compute_distance(image, ctf, angle, centroid):
        diff_image = image - mask_op(ctf * _compute_mv(angle, centroid, frequency_grid))
        return jnp.sum((diff_image * jnp.conj(diff_image)).real)

    distances = filter_bmap(
        lambda x: _compute_distance(x[0], x[1], x[2], centroids),
        xs=(images_fft, ctfs, angles),
        batch_size=n_images_in_parallel,
    )
    return jnp.argmin(distances, axis=1)


#### Hartigan Utils
def _compute_hartigan_score_single(
    image,
    angle,
    ctf,
    centroid,
    centroid_idx,
    cluster_population,
    assignment,
    accum_adj_ctf2,
    frequency_grid,
    mask_op,
):
    sign = jax.lax.cond(
        centroid_idx != assignment,
        lambda _: 1.0,
        lambda _: -1.0,
        operand=None,
    )
    adj_ctf2 = _compute_adj_mv(angle, jnp.abs(mask_op(ctf)) ** 2, frequency_grid)

    # Instantiate rotation operator to avoid recompiling multiple times
    rotation_op = RotateFFT(angle, frequency_grid, dtype=image.dtype)

    perturbation = rotation_op.adj_mv(ctf * mask_op(image)) - adj_ctf2 * centroid
    perturbation_den = accum_adj_ctf2 + sign * adj_ctf2
    perturbation = jnp.where(
        jnp.isclose(jnp.abs(perturbation_den), 0.0),
        0.0,
        perturbation / perturbation_den,
    )
    perturbed_centroid = centroid + sign * perturbation

    perturbation_norm = jnp.sum(
        jnp.abs(jnp.sqrt(accum_adj_ctf2) * (perturbed_centroid - centroid)) ** 2,
        axis=(-2, -1),
    )

    distance_to_perturbed = jnp.sum(
        jnp.abs(image - mask_op(ctf * rotation_op.mv(perturbed_centroid))) ** 2,
        axis=(-2, -1),
    )

    hartigan_score = distance_to_perturbed + sign * perturbation_norm
    return hartigan_score


@eqx.filter_vmap(in_axes=(0, 0, 0, None, None, None, 0, None, None, None))
@eqx.filter_vmap(in_axes=(None, 0, None, 0, 0, 0, None, 0, None, None))
def _compute_hartigan_score(
    image,
    angle,
    ctf,
    centroid,
    centroid_idx,
    cluster_population,
    assignment,
    accum_adj_ctf2,
    frequency_grid,
    mask_op,
):
    return jax.lax.cond(
        jnp.logical_and(centroid_idx == assignment, cluster_population <= 1),
        lambda _: -1.0,
        lambda _: _compute_hartigan_score_single(
            image,
            angle,
            ctf,
            centroid,
            centroid_idx,
            cluster_population,
            assignment,
            accum_adj_ctf2,
            frequency_grid,
            mask_op,
        ),
        operand=None,
    )


@eqx.filter_jit
def _compute_assignments_hartigan(
    images_fft,
    angles,
    ctfs,
    centroids,
    accum_adj_ctfs2,
    assignments,
    n_clusters,
    frequency_grid,
    mask_op,
    n_images_in_parallel,
):

    cluster_population = jnp.bincount(assignments, length=n_clusters)
    scores = filter_bmap(
        lambda x: _compute_hartigan_score(
            x[0],
            x[1],
            x[2],
            centroids,
            jnp.arange(n_clusters),
            cluster_population,
            x[3],
            accum_adj_ctfs2,
            frequency_grid,
            mask_op,
        ),
        xs=(images_fft, angles, ctfs, assignments),
        batch_size=n_images_in_parallel,
    )
    return jnp.argmin(scores, axis=1)
