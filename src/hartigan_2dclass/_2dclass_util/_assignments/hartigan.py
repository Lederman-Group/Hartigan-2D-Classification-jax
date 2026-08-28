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
    _adj_rotate_and_translate_image,
    _adj_rotate_image,
    Class2DAveraging,
)
from .._grid_search import HartiganHierarchicalSE3Search


class HartiganClassAssignment(eqx.Module):  # BaseClassAssignment):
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
        image_range: tuple[int, int] | None = None,
    ) -> Class2DCarry:
        return _compute_online_hartigan_assignments(
            class2d_data=data,
            class2d_carry=carry,
            n_classes=self.n_classes,
            grid_search=self.grid_search,
            rotation_options=rotation_options,
            n_classes_in_parallel=n_classes_in_parallel,
            n_angles_in_parallel=n_angles_in_parallel,
            averaging_tool=averaging_tool,
            n_images_in_parallel=n_images_in_parallel,
            image_range=image_range,
        )


def _add_or_remove_sample_from_class_average(
    class_averages: Class2DAverage,
    class_idx: Int[Array, ""],
    sign: Float[Array, ""],
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    image_config: BasicImageConfig,
    rotation_options: dict[str, Any],
) -> Class2DAverage:
    class_avg_tmp = Class2DAverage(
        lhs=class_averages.lhs[class_idx], rhs=class_averages.rhs[class_idx]
    )
    frequency_grid = image_config.get_frequency_grid(physical=False, full=False)

    shift_op = PhaseShiftFFT(shift, frequency_grid / image_config.pixel_size)
    rotation_op_complex = RotateFFT(
        angle, frequency_grid, image_fft.dtype, **rotation_options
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

    adj_ctf2 = rotation_op_real.adj_mv(jnp.abs(ctf) ** 2)

    # Match the from-scratch averaging tool: the forward model is y = T·CTF·R·μ,
    # so the adjoint applies shift-adjoint first (inner) and rotation-adjoint last
    # (outer). Rotation does not commute with the CTF or the shift, so this order
    # is what keeps the incremental update consistent with a full recompute.
    class_avg_tmp = Class2DAverage(
        lhs=class_avg_tmp.lhs + sign * adj_ctf2,
        rhs=class_avg_tmp.rhs
        + sign * rotation_op_complex.adj_mv(shift_op.adj_mv(ctf * image_fft)),
    )

    class_averages = eqx.tree_at(
        lambda x: (x.lhs, x.rhs),
        class_averages,
        replace=(
            class_averages.lhs.at[class_idx].set(class_avg_tmp.lhs),
            class_averages.rhs.at[class_idx].set(class_avg_tmp.rhs),
        ),
    )
    return class_averages


def _run_grid_search(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    class_average: Class2DAverage,
    image_config: BasicImageConfig,
    mask: FourierMask,
    grid_search: HartiganHierarchicalSE3Search,
    rotation_options: dict[str, Any],
    n_angles_in_parallel: int,
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, "2"]]:
    return grid_search.search(
        image_fft,
        ctf,
        class_average,
        image_config,
        rotation_options,
        mask,
        n_angles_in_parallel=n_angles_in_parallel,
    )


@eqx.filter_vmap(in_axes=(None, None, None, None, 0, 0, None, None, None, None, None))
def _compute_hartigan_score_per_centroid(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    class_average: Class2DAverage,
    cluster_population: Int[Array, ""],
    image_config: BasicImageConfig,
    mask: FourierMask,
    grid_search: HartiganHierarchicalSE3Search,
    rotation_options: dict[str, Any],
    n_angles_in_parallel: int,
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, "2"]]:
    # After leave-one-out removal, the sample is scored against every cluster as
    # if it were new, so no special-casing of its own cluster is needed. The only
    # exception is an empty cluster: its average is zero, so the Lloyd loss would
    # never select it — force -inf so empty clusters get reseeded.
    return jax.lax.cond(
        cluster_population == 0,
        lambda _: (-jnp.inf, jnp.zeros_like(angle), jnp.zeros_like(shift)),
        lambda _: _run_grid_search(
            image_fft,
            ctf,
            class_average,
            image_config,
            mask,
            grid_search,
            rotation_options,
            n_angles_in_parallel,
        ),
        operand=None,
    )


@eqx.filter_jit
def _compute_online_hartigan_assignments(
    class2d_data: Class2DData,
    class2d_carry: Class2DCarry,
    n_classes: int,
    grid_search: HartiganHierarchicalSE3Search,
    rotation_options: dict[str, Any],
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
    averaging_tool: Class2DAveraging,
    n_images_in_parallel: int = 100,
    image_range: tuple[int, int] | None = None,
) -> Class2DCarry:
    """Move samples between classes one at a time, Hartigan-style.

    ``image_range`` restricts the sweep to rows ``[start, stop)`` of the data; it
    defaults to every row. The minibatch driver uses it to visit only the newly
    drawn samples, while the rest of the pool -- already assigned, and backing the
    current class averages -- stays put and provides the context they are scored
    against. Rows outside the range keep their assignment and pose.
    """
    # Per-image contributions to the class averages, at the poses in the carry.
    # `update_class` sums these; precomputing them here means the two calls per
    # image below cost two masked sums instead of re-running the adjoint
    # transforms over every image. Only the row of the image being moved goes
    # stale each step, and it is rewritten in place at its new pose.
    precomputed = averaging_tool.precompute(
        class2d_data,
        class2d_carry,
        rotation_options,
        n_images_in_parallel=n_images_in_parallel,
    )

    def precomputed_view(adj_images, adj_ctfs2) -> Class2DData:
        return Class2DData(
            images_fft=adj_images,
            ctfs=adj_ctfs2,
            image_config=class2d_data["image_config"],
            mask=class2d_data["mask"],
            is_precomputed=True,
        )

    def body_fn(idx, loop_carry) -> tuple:
        # Only the adjoint arrays are threaded, not the whole `Class2DData`:
        # `is_precomputed` has to stay a Python bool for the static branch in the
        # averaging tool, and a bool leaf in a `lax` carry would be traced.
        carry, adj_images, adj_ctfs2 = loop_carry

        class_idxs = jnp.arange(n_classes)
        old_assignment = carry["assignments"][idx]
        # some assignments are -1 (unassigned, e.g. a fresh minibatch image)
        has_assignment = jnp.any(class_idxs == old_assignment)

        # 1) Leave-one-out removal. Unassign the sample, then locally recompute
        #    its old class from scratch (averaging_tool.update_class). Recomputing
        #    the sum over the remaining members avoids the float32 cancellation an
        #    incremental subtraction suffers. Skipped when the sample had no class.
        #    Image `idx`'s cached row is still at its old pose here, which is
        #    correct -- the pose has not changed yet, and it is masked out of the
        #    sum either way.
        avg_data = precomputed_view(adj_images, adj_ctfs2)
        carry["assignments"] = carry["assignments"].at[idx].set(-1)
        carry["class_populations"] = jax.lax.cond(
            has_assignment,
            lambda p: p.at[old_assignment].add(-1),
            lambda p: p,
            carry["class_populations"],
        )
        carry = jax.lax.cond(
            has_assignment,
            lambda c: averaging_tool.update_class(
                avg_data,
                c,
                old_assignment,
                rotation_options,
                n_images_in_parallel=n_images_in_parallel,
            ),
            lambda c: c,
            carry,
        )

        # 2) Score the freed sample against every cluster, using the leave-one-out
        #    averages and decremented populations. An empty cluster scores -inf,
        #    so the sample reseeds one — this pulls a just-emptied singleton
        #    straight back instead of letting the cluster die.
        hartigan_scores, opt_angles, opt_shifts = filter_bmap(
            lambda x: _compute_hartigan_score_per_centroid(
                class2d_data["images_fft"][idx],
                class2d_data["ctfs"][idx],
                carry["angles"][idx],
                carry["shifts"][idx],
                x[0],
                x[1],
                class2d_data["image_config"],
                class2d_data["mask"],
                grid_search,
                rotation_options,
                n_angles_in_parallel,
            ),
            xs=(
                carry["class_averages"],
                carry["class_populations"],
            ),
            batch_size=n_classes_in_parallel,
        )

        new_assignment = jnp.argmin(hartigan_scores)
        new_angle = opt_angles[new_assignment]
        new_shift = opt_shifts[new_assignment]

        # 3) Assign the sample to its new cluster at the grid-search pose, then
        #    locally recompute only that class (now including this sample). The
        #    sample's cached contribution has to be rebuilt at the new pose first;
        #    this is the one adjoint transform per step the precomputation costs.
        #    Note it is rebuilt from the *raw* image and CTF, not derived from the
        #    row's previous value, so nothing accumulates over the sweep.
        carry["assignments"] = carry["assignments"].at[idx].set(new_assignment)
        carry["angles"] = carry["angles"].at[idx].set(new_angle)
        carry["shifts"] = carry["shifts"].at[idx].set(new_shift)
        carry["class_populations"] = carry["class_populations"].at[new_assignment].add(1)

        adj_images = adj_images.at[idx].set(
            _adj_rotate_and_translate_image(
                class2d_data["ctfs"][idx] * class2d_data["images_fft"][idx],
                new_angle,
                new_shift,
                class2d_data["image_config"],
                rotation_options,
            )
        )
        adj_ctfs2 = adj_ctfs2.at[idx].set(
            _adj_rotate_image(
                jnp.abs(class2d_data["ctfs"][idx]) ** 2,
                new_angle,
                class2d_data["image_config"],
                rotation_options,
            )
        )

        carry = averaging_tool.update_class(
            precomputed_view(adj_images, adj_ctfs2),
            carry,
            new_assignment,
            rotation_options,
            n_images_in_parallel=n_images_in_parallel,
        )

        return carry, adj_images, adj_ctfs2

    n_pool = class2d_data["images_fft"].shape[0]
    lower, upper = (0, n_pool) if image_range is None else image_range

    new_carry, _, _ = jax.lax.fori_loop(
        lower=lower,
        upper=upper,
        body_fun=body_fn,
        init_val=(class2d_carry, precomputed["images_fft"], precomputed["ctfs"]),
    )
    return new_carry
