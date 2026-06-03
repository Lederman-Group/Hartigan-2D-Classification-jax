from typing import Any
from typing_extensions import override

import equinox as eqx
import jax
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float, Int, PRNGKeyArray

from hartigan_2dclass.operators import FourierMask, PhaseShiftFFT, RotateFFT

from .._averaging import Class2DAverage
from .._utility_classes import Class2DCarry, Class2DData
from .._utils import convert_class_averages_to_array
from .base_assignment import BaseClassAssignment


class HartiganClassAssignment(BaseClassAssignment):
    """Class for assigning clusters in K-means clustering using Hartigan's algorithm."""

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
        return _compute_assignments_bhartigan(
            images_fft=data["images_fft"],
            ctfs=data["ctfs"],
            angles=carry["angles"],
            shifts=carry["shifts"],
            class_averages=carry["class_averages"],
            n_classes=self.n_classes,
            assignments=carry["assignments"],
            image_config=data["image_config"],
            mask=data["mask"],
            rotation_options=rotation_options,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
        )


def _apply_mv_rotation_and_shift(
    image_fft: Complex[Array, "y_dim x_dim"],
    rotation_op: RotateFFT,
    shift_op: PhaseShiftFFT,
    # padded_shape: tuple[int, int],
) -> Complex[Array, "y_dim x_dim"]:
    # shape = image_fft.shape
    # transf_image = cxim.fftn(cxim.pad_to_shape(cxim.ifftn(image_fft), padded_shape))
    # transf_image = shift_op.mv(rotation_op.mv(transf_image))
    # transf_image = cxim.fftn(cxim.crop_to_shape(cxim.ifftn(transf_image), shape=shape))
    # return transf_image
    return shift_op.mv(rotation_op.mv(image_fft))


def _apply_adj_mv_rotation_and_shift(
    image_fft: Complex[Array, "y_dim x_dim"],
    rotation_op: RotateFFT,
    shift_op: PhaseShiftFFT,
    # padded_shape: tuple[int, int],
) -> Complex[Array, "y_dim x_dim"]:
    # shape = image_fft.shape
    # transf_image = cxim.fftn(cxim.pad_to_shape(cxim.ifftn(image_fft), padded_shape))
    # transf_image = rotation_op.adj_mv(shift_op.adj_mv(transf_image))
    # transf_image = cxim.fftn(cxim.crop_to_shape(cxim.ifftn(transf_image), shape=shape))
    # return transf_image
    return rotation_op.adj_mv(shift_op.adj_mv(image_fft))


#### Assignment utils ####
def _compute_hartigan_score(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    class_average: Class2DAverage,
    class_idx: Int[Array, ""],
    assignment: Int[Array, ""],
    image_config: BasicImageConfig,
    mask: FourierMask,
    rotation_options: dict[str, Any],
) -> Float[Array, ""]:
    sign = jax.lax.cond(
        class_idx != assignment,
        lambda _: 1.0,
        lambda _: -1.0,
        operand=None,
    )

    frequency_grid = image_config.get_frequency_grid(
        physical=False, full=True, padding=False
    )
    shift_op = PhaseShiftFFT(
        offset=shift, frequency_grid=frequency_grid / image_config.pixel_size
    )

    abs_ctf2 = jnp.abs(ctf) ** 2
    # abs_ctf2 = cxim.ifftn(
    #     cxim.pad_to_shape(cxim.ifftn(abs_ctf2), image_config.padded_shape)
    # )
    adj_ctf2 = RotateFFT(
        angle, frequency_grid, dtype=abs_ctf2.dtype, **rotation_options
    ).adj_mv(
        abs_ctf2,
    )
    # adj_ctf2 = cxim.fftn(
    #     cxim.crop_to_shape(cxim.ifftn(adj_ctf2), shape=image_config.shape)
    # )

    # mask_fft_corners = jnp.fft.fftshift(mask.array)

    rotation_op = RotateFFT(
        angle, frequency_grid, dtype=image_fft.dtype, **rotation_options
    )
    class_average_as_array = convert_class_averages_to_array(
        class_average, mask=mask, lp_filter=None
    )

    pert_class_average = convert_class_averages_to_array(
        Class2DAverage(
            lhs=class_average.lhs + sign * adj_ctf2,
            rhs=class_average.rhs
            + sign
            * _apply_adj_mv_rotation_and_shift(
                ctf * image_fft,
                rotation_op,
                shift_op,  # , image_config.padded_shape
            ),
        ),
        mask=mask,
        lp_filter=None,
    )

    perturbation_norm = jnp.sum(
        jnp.abs(
            jnp.sqrt(class_average.lhs) * (class_average_as_array - pert_class_average)
        ),
        # * mask_fft_corners**2,
        axis=(-2, -1),
    )

    distance_to_perturbed = jnp.sum(
        jnp.abs(
            image_fft
            - ctf
            * _apply_mv_rotation_and_shift(
                pert_class_average,
                rotation_op,
                shift_op,  # , image_config.padded_shape
            )
        ),
        # * mask_fft_corners**2,
        axis=(-2, -1),
    )

    # distance_to_perturbed = jnp.sum(
    #     jnp.abs(mask(image - ctf * rotation_op.mv(pert_class_avg))) ** 2,
    #     axis=(-2, -1),
    # )

    hartigan_score = distance_to_perturbed + sign * perturbation_norm

    return hartigan_score


@eqx.filter_vmap(in_axes=(None, None, 0, 0, 0, 0, 0, None, None, None, None))
def _compute_hartigan_score_per_centroid(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    class_average: Class2DAverage,
    centroid_idx: Int[Array, ""],
    cluster_population: Int[Array, ""],
    assignment: Int[Array, ""],
    image_config: BasicImageConfig,
    mask: FourierMask,
    rotation_options: dict[str, Any],
) -> Float[Array, ""]:
    return jax.lax.cond(
        jnp.logical_and(centroid_idx == assignment, cluster_population <= 1),
        lambda _: -jnp.inf,
        lambda _: _compute_hartigan_score(
            image_fft,
            ctf,
            angle,
            shift,
            class_average,
            centroid_idx,
            assignment,
            image_config,
            mask,
            rotation_options,
        ),
        operand=None,
    )


@eqx.filter_vmap(in_axes=(0, 0, 0, 0, None, None, None, 0, None, None, None, None))
def _compute_hartigan_score_per_image(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    angles: Float[Array, "n_images n_classes"],
    shifts: Float[Array, "n_images n_classes 2"],
    class_averages: Class2DAverage,
    cluster_population: Int[Array, " n_classes"],
    n_classes: int,
    assignment: Int[Array, ""],
    image_config: BasicImageConfig,
    mask: FourierMask,
    rotation_options: dict[str, Any],
    n_classes_in_parallel: int,
) -> Float[Array, " n_classes"]:
    return filter_bmap(
        lambda x: _compute_hartigan_score_per_centroid(
            image_fft,
            ctf,
            x[0],
            x[1],
            x[2],
            x[3],
            x[4],
            assignment,
            image_config,
            mask,
            rotation_options,
        ),
        xs=(
            angles,
            shifts,
            class_averages,
            jnp.arange(n_classes),
            cluster_population,
        ),
        batch_size=n_classes_in_parallel,
    )


@eqx.filter_jit
def _compute_assignments_bhartigan(
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    angles: Float[Array, "n_images n_classes"],
    shifts: Float[Array, "n_images n_classes 2"],
    class_averages: Class2DAverage,
    n_classes: int,
    assignments: Int[Array, " n_images"],
    image_config: BasicImageConfig,
    mask: FourierMask,
    rotation_options: dict[str, Any],
    n_images_in_parallel: int,
    n_classes_in_parallel: int,
) -> Float[Array, " n_images"]:
    cluster_population = jnp.bincount(assignments, length=n_classes)
    scores = filter_bmap(
        lambda x: _compute_hartigan_score_per_image(
            x[0],
            x[1],
            x[2],
            x[3],
            class_averages,
            cluster_population,
            n_classes,
            x[4],
            image_config,
            mask,
            rotation_options,
            n_classes_in_parallel,
        ),
        xs=(images_fft, ctfs, angles, shifts, assignments),
        batch_size=n_images_in_parallel,
    )
    return jnp.argmin(scores, axis=1)
