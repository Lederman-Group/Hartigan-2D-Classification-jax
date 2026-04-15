import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from cryojax.jax_util import filter_bmap
from jaxtyping import Array, Float, PRNGKeyArray

from hartigan_2dclass.grid_search import (
    RealSpaceHierarchicalAngleSearch,
    vmaped_angle_search,
)
from hartigan_2dclass.operators import Rotate

from ._averaging import MRAAveraging
from ._jax_util import _compute_mv


def rotation_aware_distance(
    image: Float[Array, "y_dim x_dim"],
    centroid: Float[Array, "y_dim x_dim"],
    angle_grid_search: RealSpaceHierarchicalAngleSearch,
) -> Float[Array, ""]:
    """
    Compute the minimum distance between an image and a centroid
    over all in-plane rotations.
    """
    angle = angle_grid_search.search(image, centroid)
    rotation_op = Rotate(angle, angle_grid_search.coordinate_grid, dtype=image.dtype)
    rotated_image = rotation_op.mv(image)
    return jnp.sum((rotated_image - centroid) ** 2)


def kmeans_plusplus_init(
    images: Float[Array, "n_images y_dim x_dim"],
    k: int,
    key: PRNGKeyArray,
    angle_grid_search: RealSpaceHierarchicalAngleSearch,
    coordinate_grid: Float[Array, "y_dim x_dim 2"],
    *,
    n_images_in_parallel: int = 1,
) -> Float[Array, "k y_dim x_dim"]:
    """
    K-Means++ initialization with rotation-aware distances.

    Args:
        images:            Array of shape (n, ...) containing n images.
        k:                 Number of clusters / centroids to initialize.
        key:               JAX random key.
        angle_grid_search: RealSpaceHierarchicalAngleSearch instance used to find the best
                           in-plane rotation between two images.

    Returns:
        centroids: Array of shape (k, ...) with the initial centroids.
    """

    @eqx.filter_jit
    @eqx.filter_vmap(in_axes=(0, 0, None))
    @eqx.filter_vmap(in_axes=(None, 0, 0))
    def _compute_distance(image, angle, centroid):
        # diff_image = (
        # image - mask_operator(_compute_mv(angle, centroid, coordinate_grid))
        # )

        rotated_centroid = _compute_mv(angle, centroid, coordinate_grid)
        num = jnp.abs(jnp.sum(image * rotated_centroid))
        denom = jnp.linalg.norm(image) * jnp.linalg.norm(rotated_centroid)
        return 1 - num / denom

    n = images.shape[0]

    # --- Step 1: pick first centroid uniformly at random ---
    key, subkey = jr.split(key)
    first_idx = jr.randint(subkey, shape=(), minval=0, maxval=n)
    # Work in numpy for indexing flexibility; convert back to jnp when needed
    first_idx = int(first_idx)

    centroids = [images[first_idx]]

    # --- Steps 2..k: pick each subsequent centroid via D^2 weighting ---
    for _ in range(1, k):
        current_centroids = centroids  # list of already-chosen centroids
        angles = filter_bmap(
            lambda x: vmaped_angle_search(
                x, jnp.stack(current_centroids), angle_grid_search
            ),
            xs=images,
            batch_size=n_images_in_parallel,
        )
        distances = filter_bmap(
            lambda x: _compute_distance(x[0], x[1], jnp.stack(current_centroids)),
            xs=(images, angles),
            batch_size=n_images_in_parallel,
        )
        min_distances = jnp.min(distances, axis=1)

        # Convert D^2 values to a probability distribution
        probabilities = min_distances**2  # D^2 weighting
        probabilities /= probabilities.sum()  # normalise

        # Sample one new centroid index proportionally to D^2
        key, subkey = jr.split(key)
        new_idx = jr.choice(
            subkey,
            a=n,
            shape=(),
            replace=False,
            p=jnp.array(probabilities),
        )
        centroids.append(images[int(new_idx)])

    return jnp.stack(centroids, axis=0)


def random_partition_init(
    key: PRNGKeyArray,
    images: Float[Array, "n_images y_dim x_dim"],
    n_clusters: int,
    kmeans_averager: MRAAveraging,
    *,
    n_images_in_parallel: int = 1,
):
    key_assign, key_angles = jr.split(key)

    # randomly permute np.arange(n_images)
    rand_indices = jr.permutation(key_assign, images.shape[0])
    # random assignments should be round-robin style, so
    random_assignments = jnp.arange(images.shape[0]) % n_clusters
    random_assignments = random_assignments[rand_indices]

    random_angles = jr.uniform(
        key_angles, shape=(images.shape[0], n_clusters), minval=0, maxval=360
    )

    class_averages = kmeans_averager(
        images,
        random_angles,
        random_assignments,
        n_images_in_parallel=n_images_in_parallel,
    )
    return class_averages
