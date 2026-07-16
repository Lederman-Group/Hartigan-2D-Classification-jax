import jax.numpy as jnp
import jax.random as jr
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Float, Int, PRNGKeyArray

from hartigan_2dclass.operators import LowpassFilter, RealMask

from ._averaging import MRAAveraging, MRAClassAverage


def initialize_classes(
    key: PRNGKeyArray,
    images: Float[Array, "n_images y_dim x_dim"],
    n_classes: int,
    mask_operator: RealMask,
    class2d_averaging: MRAAveraging,
    image_config: BasicImageConfig,
    *,
    n_images_in_parallel: int = 1,
) -> tuple[
    MRAClassAverage,
    Float[Array, "n_images n_clusters"],
    Float[Array, "n_images n_clusters 2"],
    Int[Array, " n_images"],
    LowpassFilter,
]:
    frequency_grid = image_config.get_frequency_grid(physical=True, full=False)
    lp_filter = LowpassFilter(
        frequency_grid,
        frequency_cutoff=1 / 60,  # 60A resolution cutoff
        grid_spacing=image_config.pixel_size,
    )

    initial_class_avgs, angles, shifts, assignments = _random_partition_init(
        key,
        images,
        n_classes,
        kmeans_averaging=class2d_averaging,
        n_images_in_parallel=n_images_in_parallel,
    )

    return (
        initial_class_avgs,
        angles,
        shifts,
        assignments,
        lp_filter,
    )


def _random_partition_init(
    key: PRNGKeyArray,
    images: Float[Array, "n_images y_dim x_dim"],
    n_clusters: int,
    kmeans_averaging: MRAAveraging,
    *,
    n_images_in_parallel: int = 1,
) -> tuple[
    MRAClassAverage,
    Float[Array, "n_images n_clusters"],
    Float[Array, "n_images n_clusters 2"],
    Int[Array, " n_images"],
]:
    key_assign, key_angles = jr.split(key)

    # randomly permute np.arange(n_images)
    rand_indices = jr.permutation(key_assign, images.shape[0])
    # random assignments should be round-robin style, so
    random_assignments = jnp.arange(images.shape[0]) % n_clusters
    random_assignments = random_assignments[rand_indices]

    # random_angles = jr.uniform(
    #     key_angles, shape=(images.shape[0], n_clusters), minval=0, maxval=360
    # )
    zero_angles = jnp.zeros((images.shape[0], n_clusters), dtype=float)
    zero_shifts = jnp.zeros((images.shape[0], n_clusters, 2), dtype=float)

    class_averages = kmeans_averaging(
        images,
        zero_angles,
        zero_shifts,
        random_assignments,
        n_images_in_parallel=n_images_in_parallel,
    )
    return class_averages, zero_angles, zero_shifts, random_assignments
