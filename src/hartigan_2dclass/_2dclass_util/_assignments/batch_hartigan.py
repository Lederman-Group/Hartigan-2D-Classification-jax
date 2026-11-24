from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float, Int, PRNGKeyArray

from hartigan_2dclass.core import Class2DAverage, Class2DCarry, Class2DData
from hartigan_2dclass.operators import FourierMask, PhaseShiftFFT, RotateFFT

from .._averaging_tool import (
    _adj_rotate_and_translate_image_batch,
    _adj_rotate_image_batch,
    Class2DAveraging,
)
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
        averaging_tool: Class2DAveraging,
        *,
        key: PRNGKeyArray | None = None,
        uncertainty: float = 0.0,
        n_images_in_parallel: int = 1,
        n_classes_in_parallel: int = 1,
        n_angles_in_parallel: int = 1,
        chunk_size: int | None = None,
        image_range: tuple[int, int] | None = None,
    ) -> Class2DCarry:
        return _compute_batch_hartigan_assignments(
            class2d_data=data,
            class2d_carry=carry,
            grid_search=self.grid_search,
            rotation_options=rotation_options,
            averaging_tool=averaging_tool,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            n_angles_in_parallel=n_angles_in_parallel,
            chunk_size=chunk_size,
            image_range=image_range,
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


def _precomputed_view(
    class2d_data: Class2DData,
    adj_images: Complex[Array, "n_images y_dim x_dim"],
    adj_ctfs2: Float[Array, "n_images y_dim x_dim"],
) -> Class2DData:
    """Wrap per-image adjoint contributions as a precomputed `Class2DData`."""
    return Class2DData(
        images_fft=adj_images,
        ctfs=adj_ctfs2,
        image_config=class2d_data["image_config"],
        mask=class2d_data["mask"],
        is_precomputed=True,
    )


def _populations_from_assignments(
    assignments: Int[Array, " n_images"], n_classes: int
) -> Int[Array, " n_classes"]:
    """Count members per class; a ``-1`` (unassigned) row counts toward nothing."""
    class_idxs = jnp.arange(n_classes)
    return jnp.sum(assignments[None, :] == class_idxs[:, None], axis=1)


@eqx.filter_jit
def _compute_batch_hartigan_assignments(
    class2d_data: Class2DData,
    class2d_carry: Class2DCarry,
    grid_search: HartiganHierarchicalSE3Search,
    rotation_options: dict[str, Any],
    averaging_tool: Class2DAveraging,
    *,
    key: PRNGKeyArray | None = None,
    uncertainty: float = 0.0,
    n_images_in_parallel: int,
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
    chunk_size: int | None = None,
    image_range: tuple[int, int] | None = None,
) -> Class2DCarry:
    """Assign images in chunks, re-averaging after each one.

    The Hartigan score is a *single-point* quantity: the SSE change from moving
    one image, assuming the class average is then re-solved. A large part of that
    gain comes from the average being free to shift toward the image, which is
    proportional to ``1 / class_average.lhs`` -- so a lightly-weighted class looks
    almost free to join. That is correct for one image and catastrophic for many:
    assign a whole batch at once and every image independently concludes the same
    thing, so they all pile into the lightest class, which then flattens the
    remaining classes to nothing. (Lloyd is immune, its score carries no such
    term.)

    Chunking bounds the damage. At most ``chunk_size`` images move before the
    averages are recomputed, and the recompute raises the receiving class' ``lhs``
    and removes the incentive. ``chunk_size=1`` is online Hartigan; ``chunk_size``
    equal to the number of images being assigned is the unstable single-shot
    batch.

    The averages must stay backed by data across chunks, or a class emptied by the
    first chunk is scored ``+inf`` forever. In the minibatch driver that is what
    the retained-batch pool is for; with ``image_range`` the sweep touches only the
    new rows and the retained rows hold the classes up.

    ``image_range`` restricts the sweep to rows ``[start, stop)`` (default: every
    row). Rows outside it keep their assignment and pose but still count toward
    the class averages.
    """
    n_images = class2d_data["images_fft"].shape[0]
    n_classes = class2d_carry["class_populations"].shape[0]
    start, stop = (0, n_images) if image_range is None else image_range
    n_to_assign = stop - start
    chunk = n_to_assign if chunk_size is None else min(chunk_size, n_to_assign)
    # ceil division; a final partial chunk is slid back to overlap the previous
    # one (`dynamic_slice` clamps), which just re-scores a few rows -- harmless,
    # since a re-scored row is removed from its class before being placed again.
    n_chunks = -(-n_to_assign // chunk)

    # Per-image contributions to the class averages, so the re-average after each
    # chunk is a masked sum rather than a full pass of adjoint transforms.
    precomputed = averaging_tool.precompute(
        class2d_data,
        class2d_carry,
        rotation_options,
        n_images_in_parallel=n_images_in_parallel,
    )

    def body_fn(k, loop_carry):
        carry, adj_images, adj_ctfs2 = loop_carry
        lo = start + k * chunk

        images = jax.lax.dynamic_slice_in_dim(class2d_data["images_fft"], lo, chunk)
        ctfs = jax.lax.dynamic_slice_in_dim(class2d_data["ctfs"], lo, chunk)
        angles = jax.lax.dynamic_slice_in_dim(carry["angles"], lo, chunk)
        shifts = jax.lax.dynamic_slice_in_dim(carry["shifts"], lo, chunk)
        assignments = jax.lax.dynamic_slice_in_dim(carry["assignments"], lo, chunk)

        hartigan_scores, opt_angles, opt_shifts = filter_bmap(
            lambda x: _hartigan_score_batch_over_centroids(
                x[0],
                x[1],
                x[2],
                x[3],
                x[4],
                carry["class_averages"],
                carry["class_populations"],
                class2d_data["image_config"],
                class2d_data["mask"],
                grid_search,
                rotation_options,
                n_classes_in_parallel,
                n_angles_in_parallel,
            ),
            xs=(images, ctfs, angles, shifts, assignments),
            batch_size=n_images_in_parallel,
        )

        new_assignments = jnp.argmin(hartigan_scores, axis=1)
        rows = jnp.arange(chunk)
        new_angles = opt_angles[rows, new_assignments]
        new_shifts = opt_shifts[rows, new_assignments]

        carry["assignments"] = jax.lax.dynamic_update_slice_in_dim(
            carry["assignments"],
            new_assignments.astype(carry["assignments"].dtype),
            lo,
            0,
        )
        carry["angles"] = jax.lax.dynamic_update_slice_in_dim(
            carry["angles"], new_angles, lo, 0
        )
        carry["shifts"] = jax.lax.dynamic_update_slice_in_dim(
            carry["shifts"], new_shifts, lo, 0
        )
        carry["class_populations"] = _populations_from_assignments(
            carry["assignments"], n_classes
        )

        # The chunk's poses changed, so its cached contributions are stale.
        # Rebuild them from the raw image and CTF (not from their previous value,
        # so nothing accumulates over the chunks).
        adj_images = jax.lax.dynamic_update_slice_in_dim(
            adj_images,
            _adj_rotate_and_translate_image_batch(
                ctfs * images,
                new_angles,
                new_shifts,
                class2d_data["image_config"],
                n_images_in_parallel=n_images_in_parallel,
                rotation_options=rotation_options,
            ),
            lo,
            0,
        )
        adj_ctfs2 = jax.lax.dynamic_update_slice_in_dim(
            adj_ctfs2,
            _adj_rotate_image_batch(
                jnp.abs(ctfs) ** 2,
                new_angles,
                class2d_data["image_config"],
                n_images_in_parallel=n_images_in_parallel,
                rotation_options=rotation_options,
            ),
            lo,
            0,
        )

        # Re-average so the next chunk is scored against updated templates. This
        # is the step that removes the flooding incentive. `centers_rhs=False`:
        # re-centering would move every image's shift and invalidate every cached
        # contribution, so the driver centers once after the sweep instead.
        carry = averaging_tool(
            data=_precomputed_view(class2d_data, adj_images, adj_ctfs2),
            carry=carry,
            rotation_options=rotation_options,
            centers_rhs=False,
            n_images_in_parallel=n_images_in_parallel,
        )

        return carry, adj_images, adj_ctfs2

    new_carry, _, _ = jax.lax.fori_loop(
        lower=0,
        upper=n_chunks,
        body_fun=body_fn,
        init_val=(class2d_carry, precomputed["images_fft"], precomputed["ctfs"]),
    )
    return new_carry
