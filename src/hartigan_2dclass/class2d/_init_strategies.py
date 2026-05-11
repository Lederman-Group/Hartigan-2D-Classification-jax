import jax.numpy as jnp
import jax.random as jr
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float, Int, PRNGKeyArray

from hartigan_2dclass.operators import FourierMask, LowpassFilter

from ._averaging import Class2DAverage, Class2DAveraging


def initialize_classes(
    key: PRNGKeyArray,
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    n_classes: int,
    mask_operator: FourierMask,
    class2d_averaging: Class2DAveraging,
    image_config: BasicImageConfig,
    *,
    n_images_in_parallel: int = 1,
) -> tuple[
    Class2DAverage,
    Float[Array, "n_images n_classes"],
    Float[Array, "n_images n_classes 2"],
    Int[Array, " n_images"],
    LowpassFilter,
]:
    frequency_grid = image_config.get_frequency_grid(physical=True, full=True)
    lp_filter = LowpassFilter(
        frequency_grid,
        frequency_cutoff=1 / 60,  # 60A resolution cutoff
        grid_spacing=image_config.pixel_size,
    )

    initial_class_avgs, angles, shifts, assignments = _random_partition_init(
        key,
        images_fft=images_fft,
        ctfs=ctfs,
        n_classes=n_classes,
        class2d_averaging=class2d_averaging,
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
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    n_classes: int,
    class2d_averaging: Class2DAveraging,
    *,
    n_images_in_parallel: int = 1,
):
    key_assign, key_angles = jr.split(key)

    # randomly permute np.arange(n_images)
    rand_indices = jr.permutation(key_assign, images_fft.shape[0])
    # random assignments should be round-robin style, so
    random_assignments = jnp.arange(images_fft.shape[0]) % n_classes
    random_assignments = random_assignments[rand_indices]

    # random_angles = jr.uniform(
    #     key_angles, shape=(images.shape[0], n_clusters), minval=0, maxval=360
    # )
    zero_angles = jnp.zeros((images_fft.shape[0], n_classes), dtype=float)
    zero_shifts = jnp.zeros((images_fft.shape[0], n_classes, 2), dtype=float)

    class_averages, _ = class2d_averaging(
        images_fft,
        ctfs,
        zero_angles,
        zero_shifts,
        random_assignments,
        n_images_in_parallel=n_images_in_parallel,
        centers_rhs=False,
    )
    return class_averages, zero_angles, zero_shifts, random_assignments
