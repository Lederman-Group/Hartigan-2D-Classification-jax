from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float, Int, PRNGKeyArray

from hartigan_2dclass.core import Class2DAverage, Class2DCarry, Class2DData
from hartigan_2dclass.operators import FourierMask, PhaseShiftFFT, RotateFFT

from .._grid_search import HartiganHierarchicalSE3Search


class BatchHartiganClassAssignment(eqx.Module):  # BaseClassAssignment):
    """Class for assigning clusters in K-means clustering using Hartigan's algorithm."""

    n_classes: int
    grid_search: HartiganHierarchicalSE3Search

    # @override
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
        n_angles_in_parallel: int = 1,
    ) -> Class2DCarry:
        return _compute_batch_hartigan_assignments(
            class2d_data=data,
            class2d_carry=carry,
            grid_search=self.grid_search,
            rotation_options=rotation_options,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            n_angles_in_parallel=n_angles_in_parallel,
        )


#### Assignment utils ####
def _remove_sample_from_class_average(
    class_average: Class2DAverage,
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    image_config: BasicImageConfig,
    rotation_options: dict[str, Any],
) -> Class2DAverage:
    frequency_grid = image_config.get_frequency_grid(physical=False, full=False)

    shift_op = PhaseShiftFFT(shift, frequency_grid / image_config.pixel_size)
    rotation_op_complex = RotateFFT(
        angle, frequency_grid, class_average.rhs.dtype, **rotation_options
    )
    # The CTF lives in Fourier space already, so it must be rotated without the
    # fftshift phase -- see `RotateFFT.applies_fftshift_phase`.
    rotation_op_real = RotateFFT(
        angle,
        frequency_grid,
        ctf.dtype,
        applies_fftshift_phase=False,
        **rotation_options,
    )

    adj_ctf2 = rotation_op_real.adj_mv(ctf**2)

    # Match the from-scratch averaging tool: the forward model is y = T·CTF·R·μ,
    # so the adjoint applies shift-adjoint first (inner) and rotation-adjoint last
    # (outer). Rotation does not commute with the CTF or the shift, so this order
    # is what keeps the incremental update consistent with a full recompute.
    return Class2DAverage(
        lhs=class_average.lhs - adj_ctf2,
        rhs=class_average.rhs
        - rotation_op_complex.adj_mv(shift_op.adj_mv(ctf * image_fft)),
    )


def _run_grid_search(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    class_average: Class2DAverage,
    class_idx: Int[Array, ""],
    assignment: Int[Array, ""],
    image_config: BasicImageConfig,
    mask: FourierMask,
    grid_search: HartiganHierarchicalSE3Search,
    rotation_options: dict[str, Any],
    n_angles_in_parallel: int,
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, "2"]]:
    class_average_tmp = jax.lax.cond(
        assignment == class_idx,
        lambda x: _remove_sample_from_class_average(
            x, image_fft, ctf, angle, shift, image_config, rotation_options
        ),
        lambda x: x,
        operand=class_average,
    )
    return grid_search.search(
        image_fft,
        ctf,
        class_average_tmp,
        image_config,
        rotation_options,
        mask,
        n_angles_in_parallel=n_angles_in_parallel,
    )


@eqx.filter_vmap(
    in_axes=(None, None, None, None, 0, 0, 0, None, None, None, None, None, None)
)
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
    grid_search: HartiganHierarchicalSE3Search,
    rotation_options: dict[str, Any],
    n_angles_in_parallel: int,
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, "2"]]:
    return jax.lax.cond(
        cluster_population == 0,
        # Empty clusters are scored +inf so the batch argmin never selects them
        # (a -inf would flood *every* image into them at once, since no
        # re-average happens between images). They are reseeded explicitly in
        # _reseed_empty_clusters after the assignment.
        lambda _: (jnp.inf, jnp.zeros_like(angle), jnp.zeros_like(shift)),
        lambda _: jax.lax.cond(
            jnp.logical_and(centroid_idx == assignment, cluster_population <= 1),
            lambda _: (-jnp.inf, angle, shift),
            lambda _: _run_grid_search(
                image_fft,
                ctf,
                angle,
                shift,
                class_average,
                centroid_idx,
                assignment,
                image_config,
                mask,
                grid_search,
                rotation_options,
                n_angles_in_parallel,
            ),
            operand=None,
        ),
        operand=None,
    )


@eqx.filter_vmap(in_axes=(0, 0, 0, 0, 0, None, None, None, None, None, None, None, None))
def _hartigan_score_batch_over_centroids(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    assignment: Int[Array, ""],
    class_averages: Class2DAverage,
    class_populations: Int[Array, " n_classes"],
    image_config: BasicImageConfig,
    mask: FourierMask,
    grid_search: HartiganHierarchicalSE3Search,
    rotation_options: dict[str, Any],
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
) -> tuple[
    Float[Array, " n_classes"], Float[Array, " n_classes"], Float[Array, " n_classes 2"]
]:
    n_classes = class_averages.lhs.shape[0]
    return filter_bmap(
        lambda x: _compute_hartigan_score_per_centroid(
            image_fft,
            ctf,
            angle,
            shift,
            x[0],
            x[1],
            x[2],
            assignment,
            image_config,
            mask,
            grid_search,
            rotation_options,
            n_angles_in_parallel,
        ),
        xs=(class_averages, jnp.arange(n_classes), class_populations),
        batch_size=n_classes_in_parallel,
    )


# def _reseed_empty_clusters(
#     assignments: Int[Array, " n_images"],
#     angles: Float[Array, " n_images"],
#     shifts: Float[Array, "n_images 2"],
#     min_loss: Float[Array, " n_images"],
#     n_classes: int,
# ) -> tuple[
#     Int[Array, " n_images"], Float[Array, " n_images"], Float[Array, "n_images 2"]
# ]:
#     """Give every empty cluster a seed by moving the worst-fitting image into it.

#     For each empty cluster we pick the still-eligible image with the largest
#     distance to its assigned cluster (the worst fit) and reassign it, resetting
#     its pose to the identity. Only images whose current cluster has more than one
#     member are eligible, so reseeding one cluster never empties another.
#     """

#     def body(c, state):
#         assignments, angles, shifts = state
#         pops = jnp.bincount(assignments, length=n_classes)
#         is_empty = pops[c] == 0

#         # only images sitting in clusters with >1 member can be donated
#         donor_population = pops[assignments]
#         eligible = donor_population > 1
#         candidate_loss = jnp.where(eligible, min_loss, -jnp.inf)
#         cand = jnp.argmax(candidate_loss)

#         def _reseed(state):
#             assignments, angles, shifts = state
#             return (
#                 assignments.at[cand].set(c),
#                 angles.at[cand].set(jnp.zeros_like(angles[cand])),
#                 shifts.at[cand].set(jnp.zeros_like(shifts[cand])),
#             )

#         return jax.lax.cond(
#             is_empty, _reseed, lambda s: s, (assignments, angles, shifts))

#     return jax.lax.fori_loop(0, n_classes, body, (assignments, angles, shifts))


@eqx.filter_jit
def _compute_batch_hartigan_assignments(
    class2d_data: Class2DData,
    class2d_carry: Class2DCarry,
    grid_search: HartiganHierarchicalSE3Search,
    rotation_options: dict[str, Any],
    *,
    key: PRNGKeyArray | None = None,
    uncertainty: float = 0.0,
    n_images_in_parallel: int,
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
) -> Class2DCarry:
    hartigan_scores, angles, shifts = filter_bmap(
        lambda x: _hartigan_score_batch_over_centroids(
            x[0],
            x[1],
            x[2],
            x[3],
            x[4],
            class2d_carry["class_averages"],
            class2d_carry["class_populations"],
            class2d_data["image_config"],
            class2d_data["mask"],
            grid_search,
            rotation_options,
            n_classes_in_parallel,
            n_angles_in_parallel,
        ),
        xs=(
            class2d_data["images_fft"],
            class2d_data["ctfs"],
            class2d_carry["angles"],
            class2d_carry["shifts"],
            class2d_carry["assignments"],
        ),
        batch_size=n_images_in_parallel,
    )

    new_assignments = jnp.argmin(hartigan_scores, axis=1)
    # min_loss = jnp.min(hartigan_scores, axis=1)

    n_images = new_assignments.shape[0]
    n_classes = class2d_carry["class_populations"].shape[0]
    selected_angles = angles[jnp.arange(n_images), new_assignments]
    selected_shifts = shifts[jnp.arange(n_images), new_assignments]

    # # Empty clusters scored +inf above, so none were selected. Reseed them
    # # explicitly with the worst-fitting images (batch analogue of the online
    # # one-image-at-a-time reseed).
    # new_assignments, selected_angles, selected_shifts = _reseed_empty_clusters(
    #     new_assignments, selected_angles, selected_shifts, min_loss, n_classes
    # )

    class2d_carry["assignments"] = new_assignments
    class2d_carry["angles"] = selected_angles
    class2d_carry["shifts"] = selected_shifts
    class2d_carry["class_populations"] = jnp.bincount(new_assignments, length=n_classes)

    return class2d_carry
