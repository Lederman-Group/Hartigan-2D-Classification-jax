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
        averaging_tool,
        *,
        key: PRNGKeyArray | None = None,
        uncertainty: float = 0.0,
        n_images_in_parallel: int = 1,
        n_classes_in_parallel: int = 1,
        n_angles_in_parallel: int = 1,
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
    frequency_grid = image_config.get_frequency_grid(physical=False, full=True)

    shift_op = PhaseShiftFFT(shift, frequency_grid / image_config.pixel_size)
    rotation_op_complex = RotateFFT(
        angle, frequency_grid, image_fft.dtype, **rotation_options
    )
    rotation_op_real = RotateFFT(angle, frequency_grid, ctf.dtype, **rotation_options)

    adj_ctf2 = rotation_op_real.adj_mv(ctf**2)

    # Match the from-scratch averaging tool: the forward model is y = T·CTF·R·μ,
    # so the adjoint applies shift-adjoint first (inner) and rotation-adjoint last
    # (outer). Rotation does not commute with the CTF or the shift, so this order
    # is what keeps the incremental update consistent with a full recompute.
    class_avg_tmp = Class2DAverage(
        lhs=class_avg_tmp.lhs + sign * adj_ctf2,
        rhs=class_avg_tmp.rhs
        + sign * rotation_op_complex.adj_mv(ctf * shift_op.adj_mv(image_fft)),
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
    averaging_tool,
) -> Class2DCarry:
    def body_fn(idx, carry: Class2DCarry) -> Class2DCarry:
        old_assignment = carry["assignments"][idx]
        class_idxs = jnp.arange(n_classes)

        # check if sample has been assigned to a class
        # some assignments are -1, this removes that problem
        has_assignment = jnp.any(class_idxs == old_assignment)
        class_avgs = carry["class_averages"]

        # Only remove the sample from its current cluster if that cluster has
        # more than one member. Subtracting the sole member would empty the
        # cluster; instead we leave it in place. A singleton's average is itself,
        # so it scores ~0 against its own cluster and stays there naturally.
        old_population = jnp.where(
            has_assignment, carry["class_populations"][old_assignment], 0
        )
        should_remove = jnp.logical_and(has_assignment, old_population > 1)

        class_avgs = jax.lax.cond(
            should_remove,
            lambda _: _add_or_remove_sample_from_class_average(
                class_avgs,
                old_assignment,
                jnp.asarray(-1.0),
                class2d_data["images_fft"][idx],
                class2d_data["ctfs"][idx],
                carry["angles"][idx],
                carry["shifts"][idx],
                class2d_data["image_config"],
                rotation_options,
            ),
            lambda _: class_avgs,
            None,
        )
        # keep populations consistent with the removal above
        carry["class_populations"] = jax.lax.cond(
            should_remove,
            lambda _: carry["class_populations"].at[old_assignment].add(-1),
            lambda _: carry["class_populations"],
            operand=None,
        )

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
                class_avgs,
                carry["class_populations"],
            ),
            batch_size=n_classes_in_parallel,
        )

        new_assignment = jnp.argmin(hartigan_scores)
        carry["assignments"] = carry["assignments"].at[idx].set(new_assignment)

        # carry["class_populations"] = jax.lax.cond(
        #     has_assignment,
        #     lambda _: carry["class_populations"].at[old_assignment].add(-1),
        #     lambda _: carry["class_populations"],
        #     operand=None,
        # )
        # carry["class_populations"] = (
        #     carry["class_populations"].at[new_assignment].add(1)
        # )

        # class_avgs =  _add_or_remove_sample_from_class_average(
        #     class_avgs,
        #     new_assignment,
        #     jnp.asarray(1.0),
        #     class2d_data["images_fft"][idx],
        #     class2d_data["ctfs"][idx],
        #     opt_angles[new_assignment],
        #     opt_shifts[new_assignment],
        #     class2d_data["image_config"],
        #     rotation_options,
        # )

        carry["shifts"] = carry["shifts"].at[idx].set(opt_shifts[new_assignment])
        carry["angles"] = carry["angles"].at[idx].set(opt_angles[new_assignment])
        carry["class_populations"] = jnp.bincount(carry["assignments"], length=n_classes)

        # carry["class_averages"] = class_avgs
        carry = averaging_tool(
            data=class2d_data,
            carry=carry,
            centers_rhs=False,
            rotation_options=rotation_options,
            n_images_in_parallel=100,
        )

        return carry

    new_carry = jax.lax.fori_loop(
        lower=0,
        upper=class2d_data["images_fft"].shape[0],
        body_fun=body_fn,
        init_val=class2d_carry,
    )
    return new_carry
