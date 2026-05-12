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
from .base_assignment import BaseClassAssignment


class HartiganClassAssignment(BaseClassAssignment, stric=True):
    """Class for assigning clusters in K-means clustering using Hartigan's algorithm."""

    n_classes: int

    @override
    def __call__(
        self,
        data: Class2DData,
        carry: Class2DCarry,
        image_config: BasicImageConfig,
        mask: FourierMask,
        *,
        key: PRNGKeyArray | None = None,
        uncertainty: float = 0.0,
        n_images_in_parallel: int = 1,
        n_classes_in_parallel: int = 1,
    ) -> Int[Array, " n_images"]:
        return _compute_assignments_bhartigan(
            images_fft=data.images_fft,
            ctfs=data.ctfs,
            angles=data.angles,
            shifts=data.shifts,
            class_averages=carry.class_averages,
            n_classes=self.n_classes,
            assignments=carry.assignments,
            image_config=image_config,
            mask=mask,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
        )


def _apply_mv_rotation_and_shift(
    image_fft: Complex[Array, "y_dim x_dim"],
    rotation_op: RotateFFT,
    shift_op: PhaseShiftFFT,
) -> Complex[Array, "y_dim x_dim"]:
    return shift_op.mv(rotation_op.mv(image_fft))
    # return rotation_op.mv(image)


def _apply_adj_mv_rotation_and_shift(
    image_fft: Complex[Array, "y_dim x_dim"],
    rotation_op: RotateFFT,
    shift_op: PhaseShiftFFT,
) -> Complex[Array, "y_dim x_dim"]:
    return rotation_op.adj_mv(shift_op.adj_mv(image_fft))
    # return rotation_op.adj_mv(image_fft)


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
) -> Float[Array, ""]:
    sign = jax.lax.cond(
        class_idx != assignment,
        lambda _: 1.0,
        lambda _: -1.0,
        operand=None,
    )

    frequency_grid = image_config.get_frequency_grid(physical=False, full=True)
    shift_op = PhaseShiftFFT(offset=shift, frequency_grid=frequency_grid)

    abs_ctf2 = jnp.abs(ctf) ** 2
    adj_ctf2 = RotateFFT(angle, frequency_grid, dtype=abs_ctf2.dtype).adj_mv(
        abs_ctf2,
    )

    rotation_op = RotateFFT(angle, frequency_grid, dtype=image_fft.dtype)

    class_average_as_array = class_average.get(
        image_config=image_config,
        mask=mask,
        centers_image=False,
        filter=None,
    )

    pert_class_average = Class2DAverage(
        lhs=class_average.lhs + sign * adj_ctf2,
        rhs=class_average.rhs
        + sign * _apply_adj_mv_rotation_and_shift(ctf * image_fft, rotation_op, shift_op),
    ).get(
        image_config=image_config,
        mask=mask,
        centers_image=False,
        filter=None,
    )

    perturbation_norm = jnp.sum(
        jnp.abs(
            jnp.sqrt(class_average.lhs) * (class_average_as_array - pert_class_average)
        )
        ** 2,
        axis=(-2, -1),
    )

    distance_to_perturbed = jnp.sum(
        jnp.abs(
            image_fft
            - mask(
                ctf
                * _apply_mv_rotation_and_shift(pert_class_average, rotation_op, shift_op)
            )
        )
        ** 2,
        axis=(-2, -1),
    )

    # distance_to_perturbed = jnp.sum(
    #     jnp.abs(mask(image - ctf * rotation_op.mv(pert_class_avg))) ** 2,
    #     axis=(-2, -1),
    # )

    hartigan_score = distance_to_perturbed + sign * perturbation_norm

    return hartigan_score


@eqx.filter_vmap(in_axes=(None, None, 0, 0, 0, 0, 0, None, None, None))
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
        ),
        operand=None,
    )


@eqx.filter_vmap(in_axes=(0, 0, 0, 0, None, None, None, 0, None, None, None))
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
            n_classes_in_parallel,
        ),
        xs=(images_fft, ctfs, angles, shifts, assignments),
        batch_size=n_images_in_parallel,
    )
    return jnp.argmin(scores, axis=1)
