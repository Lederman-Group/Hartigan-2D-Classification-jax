from typing import Any

import equinox as eqx
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap, make_filter_spec
from jaxtyping import Array, Complex, Float

from hartigan_2dclass.core import Class2DCarry, Class2DData
from hartigan_2dclass.operators import PhaseShiftFFT, RotateFFT

from . import convert_class_averages_to_array


DATA_VMAP_AXES = dict(
    images_fft=0,
    ctfs=0,
    image_config=None,
    mask=None,
    is_precomputed=None,
)

CARRY_VMAP_AXES = dict(
    data_indices=0,
    assignments=0,
    angles=0,
    shifts=0,
    class_averages=None,
    class_populations=None,
)


def where_vmap_carry(carry: Class2DCarry):
    return (carry["angles"], carry["shifts"], carry["assignments"], carry["data_indices"])


def where_vmap_carry_data(carry: Class2DCarry):
    return (carry["assignments"], carry["angles"], carry["shifts"])


def where_vmap_data(data: Class2DData):
    return (
        data["images_fft"],
        data["ctfs"],
    )


@eqx.filter_vmap(in_axes=(DATA_VMAP_AXES, CARRY_VMAP_AXES, None, None))
def _compute_residual_sum_squared(
    data: Class2DData,
    carry: Class2DCarry,
    class_averages: Complex[Array, "n_classes y_dim x_dim"],
    rotation_options: dict[str, Any],
) -> Float[Array, ""]:
    """Compute the residual of an image with respect to its assigned class average.

    The residual is computed as the difference between the image and the
    assigned class average, after applying the rotation and shift specified
    by `angle` and `shift`.
    """

    frequency_grid = data["image_config"].get_frequency_grid(
        physical=False, full=False, padding=False
    )
    rotation_op = RotateFFT(
        carry["angles"], frequency_grid, class_averages.dtype, **rotation_options
    )
    shift_op = PhaseShiftFFT(
        carry["shifts"],
        frequency_grid / data["image_config"].pixel_size,
    )

    image_fft_m = data["mask"](data["images_fft"])
    rotated_class_average = rotation_op.mv(class_averages[carry["assignments"]])

    residual = image_fft_m - data["ctfs"] * shift_op.mv(rotated_class_average)

    return jnp.sum((residual * residual.conj()).real)


@eqx.filter_jit
def compute_kmeans_loss(
    data: Class2DData,
    carry: Class2DCarry,
    rotation_options: dict[str, Any],
    n_images_in_parallel: int = 1,
) -> Float[Array, ""]:
    """Compute the k-means loss for the current assignments.

    This is the sum of squared distances between each image and its assigned
    class average.
    """

    class_averages = convert_class_averages_to_array(
        carry["class_averages"],  # mask=data["mask"]
    )

    data_filter_spec = make_filter_spec(data, where=where_vmap_data)
    data_vmap, data_novmap = eqx.partition(data, data_filter_spec)

    carry_filter_spec = make_filter_spec(carry, where=where_vmap_carry)
    carry_vmap, carry_novmap = eqx.partition(carry, carry_filter_spec)

    all_residuals = filter_bmap(
        lambda x: _compute_residual_sum_squared(
            eqx.combine(x[0], data_novmap),
            eqx.combine(x[1], carry_novmap),
            class_averages,
            rotation_options,
        ),
        xs=(data_vmap, carry_vmap),
        batch_size=n_images_in_parallel,
    )
    return jnp.sum(all_residuals)
