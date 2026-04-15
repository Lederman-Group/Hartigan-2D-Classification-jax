from typing import Literal

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float, PRNGKeyArray

from hartigan_2dclass.grid_search import FourierSpaceHierarchicalAngleSearch
from hartigan_2dclass.operators import FourierMask, LowpassFilter

from ._assignment import LloydClusterAssigner
from ._averaging import Class2DAveraging
from ._grid_search_utils import vmaped_angle_search_with_ctf
from ._jax_util import _compute_mv


def initialize_classes(
    init_method: Literal["kmeans++", "random partition", "random centers"],
    key: PRNGKeyArray,
    images: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    n_classes: int,
    angle_grid_search: FourierSpaceHierarchicalAngleSearch,
    mask_operator: FourierMask,
    class2d_averaging: Class2DAveraging,
    lloyd_assigner: LloydClusterAssigner,
    image_config: BasicImageConfig,
    *,
    n_images_in_parallel: int = 1,
) -> Complex[Array, "n_clusters y_dim x_dim"]:
    frequency_grid = image_config.get_frequency_grid(physical=True, full=True)
    lp_filter = LowpassFilter(
        frequency_grid,
        frequency_cutoff=1 / 60,  # 60A resolution cutoff
        grid_spacing=image_config.pixel_size,
    )
    filter_fn = eqx.filter_vmap(lambda x: lp_filter(x), in_axes=0)

    if init_method in ["random centers", "kmeans++"]:
        if init_method == "random centers":
            initial_class_avgs = jr.choice(key, images, (n_classes,), replace=False)
        else:
            initial_class_avgs = kmeans_plusplus_init(
                images,
                n_classes,
                key,
                angle_grid_search,
                frequency_grid,
                n_images_in_parallel=n_images_in_parallel,
            )
        angles = filter_bmap(
            lambda x: vmaped_angle_search_with_ctf(
                x, None, initial_class_avgs, angle_grid_search
            ),
            xs=images,
            batch_size=n_images_in_parallel,
        )
        assignments = lloyd_assigner(
            images,
            ctfs,
            angles,
            initial_class_avgs,
            n_images_in_parallel=n_images_in_parallel,
        )

        initial_class_avgs = class2d_averaging(
            images,
            ctfs,
            angles,
            assignments,
            n_images_in_parallel=n_images_in_parallel,
        ).get(mask_operator)
        initial_class_avgs = filter_fn(initial_class_avgs)

    elif init_method == "random partition":
        initial_class_avgs = random_partition_init(
            key,
            images,
            ctfs,
            n_classes,
            class2d_averaging=class2d_averaging,
            n_images_in_parallel=n_images_in_parallel,
        ).get(mask_operator)
        initial_class_avgs = filter_fn(initial_class_avgs)

    else:
        raise ValueError(f"Invalid init_method: {init_method}")

    return initial_class_avgs


def kmeans_plusplus_init(
    images: Complex[Array, "n_images y_dim x_dim"],
    n_classes: int,
    key: PRNGKeyArray,
    angle_grid_search: FourierSpaceHierarchicalAngleSearch,
    frequency_grid: Float[Array, "y_dim x_dim 2"],
    *,
    n_images_in_parallel: int = 1,
) -> Complex[Array, "k y_dim x_dim"]:
    """
    K-Means++ initialization with rotation-aware distances.

    Args:
        images:            Array of shape (n, ...) containing n images.
        k:                 Number of clusters / centroids to initialize.
        key:               JAX random key.
        angle_grid_search: RealSpaceHierarchicalAngleSearch instance used to find the best
                           in-plane rotation between two images.
        frequency_grid:    Array of shape (y_dim, x_dim, 2) containing the frequency grid.

    Returns:
        centroids: Array of shape (k, ...) with the initial centroids.
    """

    @eqx.filter_jit
    @eqx.filter_vmap(in_axes=(0, None))
    @eqx.filter_vmap(in_axes=(None, 0))
    def _compute_distance(image, centroid):
        angle = angle_grid_search.search(image, centroid)
        rotated_centroid = _compute_mv(angle, centroid, frequency_grid)
        diff = image - rotated_centroid
        return jnp.sum(diff * jnp.conj(diff)).real

        # rotated_centroid = _compute_mv(angle, centroid, coordinate_grid)
        # num = jnp.abs(jnp.sum(image * rotated_centroid))
        # denom = jnp.linalg.norm(image) * jnp.linalg.norm(rotated_centroid)
        # return 1 - num / denom

    n = images.shape[0]

    # --- Step 1: pick first centroid uniformly at random ---
    key, subkey = jr.split(key)
    first_idx = jr.randint(subkey, shape=(), minval=0, maxval=n)
    # Work in numpy for indexing flexibility; convert back to jnp when needed
    first_idx = int(first_idx)

    centroids = [images[first_idx]]

    # --- Steps 2..k: pick each subsequent centroid via D^2 weighting ---
    for _ in range(1, n_classes):
        current_centroids = centroids  # list of already-chosen centroids

        distances = filter_bmap(
            lambda x: _compute_distance(x, jnp.stack(current_centroids)),
            xs=images,
            batch_size=n_images_in_parallel,
        )
        min_distances = jnp.min(distances, axis=1)

        # Convert D^2 values to a probability distribution
        probabilities = min_distances  # D^2 weighting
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
    images: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    n_clusters: int,
    class2d_averaging: Class2DAveraging,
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

    class_averages = class2d_averaging(
        images,
        ctfs,
        random_angles,
        random_assignments,
        n_images_in_parallel=n_images_in_parallel,
    )
    return class_averages
