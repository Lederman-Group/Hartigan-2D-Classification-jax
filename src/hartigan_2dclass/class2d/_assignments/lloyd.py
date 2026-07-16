from typing import Any
from typing_extensions import override

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float, Int, PRNGKeyArray

from hartigan_2dclass.operators import FourierMask, PhaseShiftFFT, RotateFFT

from .._utility_classes import Class2DCarry, Class2DData
from .._utils import convert_class_averages_to_array
from .base_assignment import BaseClassAssignment


class LloydClassAssignment(BaseClassAssignment):
    """Class for assigning clusters in K-means clustering using Lloyd's algorithm."""

    n_classes: int

    @override
    def __call__(
        self,
        data: Class2DData,
        carry: Class2DCarry,
        rotation_options: dict[str, Any],
        *,
        key: PRNGKeyArray | None = None,
        uncertainty: float = 0.0,
        n_images_in_parallel: int = 1,
        n_classes_in_parallel: int = 1,
    ) -> Int[Array, " n_images"]:
        class_averages_as_array = convert_class_averages_to_array(
            carry["class_averages"], mask=data["mask"], lp_filter=None
        )
        return _compute_lloyd_assignments(
            images_fft=data["images_fft"],
            ctfs=data["ctfs"],
            angles=carry["angles"],
            shifts=carry["shifts"],
            class_averages=class_averages_as_array,
            image_config=data["image_config"],
            mask=data["mask"],
            rotation_options=rotation_options,
            key=key,
            uncertainty=uncertainty,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
        )


@eqx.filter_vmap(in_axes=(None, None, 0, 0, 0, None, None, None))
def _compute_distance(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    class_avg: Complex[Array, "y_dim x_dim"],
    image_config: BasicImageConfig,
    mask: FourierMask,
    rotation_options: dict[str, Any],
) -> Float[Array, ""]:
    frequency_grid = image_config.get_frequency_grid(
        physical=False, full=True, padding=False
    )

    rotation_op = RotateFFT(
        rotation_angle=angle,
        frequency_grid=frequency_grid,
        dtype=class_avg.dtype,
        **rotation_options,
    )
    shift_op = PhaseShiftFFT(
        offset=shift, frequency_grid=frequency_grid / image_config.pixel_size
    )
    # mask_fft_corners = jnp.fft.fftshift(mask.array)

    # transf_class_avg = cxim.fftn(
    #     cxim.pad_to_shape(cxim.ifftn(class_avg), shape=image_config.padded_shape),
    # )
    # transf_class_avg = rotation_op.mv(transf_class_avg)
    transf_class_avg = rotation_op.mv(class_avg)
    transf_class_avg = shift_op.mv(transf_class_avg)
    # transf_class_avg = cxim.fftn(
    #     cxim.crop_to_shape(cxim.ifftn(transf_class_avg), shape=image_config.shape)
    # )
    # diff = mask_fft_corners * (image_fft - transf_class_avg)
    diff = image_fft - ctf * transf_class_avg
    return jnp.sum((diff * jnp.conj(diff)).real)


@eqx.filter_vmap(in_axes=(0, 0, 0, 0, None, None, None, None, None))
def _compute_distance_batch_class(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    angles: Float[Array, " n_classes"],
    shifts: Float[Array, "n_classes 2"],
    class_averages: Complex[Array, "n_classes y_dim x_dim"],
    image_config: BasicImageConfig,
    mask: FourierMask,
    rotation_options: dict[str, Any],
    n_classes_in_parallel: int,
) -> Float[Array, " n_classes"]:
    return filter_bmap(
        lambda x: _compute_distance(
            image_fft,
            ctf,
            x[0],
            x[1],
            x[2],
            image_config,
            mask,
            rotation_options,
        ),
        xs=(angles, shifts, class_averages),
        batch_size=n_classes_in_parallel,
    )


@eqx.filter_jit
def _compute_lloyd_assignments(
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    angles: Float[Array, "n_images n_classes"],
    shifts: Float[Array, "n_images n_classes 2"],
    class_averages: Complex[Array, "n_classes y_dim x_dim"],
    image_config: BasicImageConfig,
    mask: FourierMask,
    rotation_options: dict[str, Any],
    *,
    key: PRNGKeyArray | None = None,
    uncertainty: float = 0.0,
    n_images_in_parallel: int,
    n_classes_in_parallel: int,
) -> Int[Array, " n_images"]:
    distances = filter_bmap(
        lambda x: _compute_distance_batch_class(
            x[0],
            x[1],
            x[2],
            x[3],
            class_averages,
            image_config,
            mask,
            rotation_options,
            n_classes_in_parallel,
        ),
        xs=(images_fft, ctfs, angles, shifts),
        batch_size=n_images_in_parallel,
    )
    if key is None or uncertainty == 0.0:
        return jnp.argmin(distances, axis=1)
    # Soft assignment: normalize distances to [0, 1] per image, then divide by
    # uncertainty. This makes uncertainty dimensionless: ~0.1 is peaked (near
    # argmin), ~1 is moderate spread, >>1 is nearly uniform.
    d_min = distances.min(axis=1, keepdims=True)
    d_shifted = distances - d_min
    spread = d_shifted.max(axis=1, keepdims=True)
    safe_spread = jnp.where(spread > 1e-12, spread, 1.0)
    logits = -d_shifted / (safe_spread * uncertainty)
    return jr.categorical(key, logits)
