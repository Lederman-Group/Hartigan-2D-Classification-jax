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
    frequency_grid = image_config.get_frequency_grid(physical=False, full=True)

    shift_op = PhaseShiftFFT(shift, frequency_grid / image_config.pixel_size)
    rotation_op_complex = RotateFFT(
        angle, frequency_grid, class_average.rhs.dtype, **rotation_options
    )
    rotation_op_real = RotateFFT(angle, frequency_grid, ctf.dtype, **rotation_options)

    adj_ctf2 = rotation_op_real.adj_mv(ctf**2)

    return Class2DAverage(
        lhs=class_average.lhs - adj_ctf2,
        rhs=class_average.rhs
        - shift_op.adj_mv(ctf * rotation_op_complex.adj_mv(image_fft)),
    )


def _add_sample_to_class_average(
    class_average: Class2DAverage,
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    image_config: BasicImageConfig,
    rotation_options: dict[str, Any],
) -> Class2DAverage:
    frequency_grid = image_config.get_frequency_grid(physical=False, full=True)

    shift_op = PhaseShiftFFT(shift, frequency_grid / image_config.pixel_size)
    rotation_op_complex = RotateFFT(
        angle, frequency_grid, class_average.rhs.dtype, **rotation_options
    )
    rotation_op_real = RotateFFT(angle, frequency_grid, ctf.dtype, **rotation_options)

    adj_ctf2 = rotation_op_real.adj_mv(ctf**2)

    return Class2DAverage(
        lhs=class_average.lhs + adj_ctf2,
        rhs=class_average.rhs
        + shift_op.adj_mv(ctf * rotation_op_complex.adj_mv(image_fft)),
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
        lambda _: (-jnp.inf, jnp.zeros_like(angle), jnp.zeros_like(shift)),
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
        hartigan_scores, opt_angles, opt_shifts = filter_bmap(
            lambda x: _compute_hartigan_score_per_centroid(
                class2d_data["images_fft"][idx],
                class2d_data["ctfs"][idx],
                carry["angles"][idx],
                carry["shifts"][idx],
                x[0],
                x[1],
                x[2],
                old_assignment,
                class2d_data["image_config"],
                class2d_data["mask"],
                grid_search,
                rotation_options,
                n_angles_in_parallel,
            ),
            xs=(
                carry["class_averages"],
                jnp.arange(n_classes),
                carry["class_populations"],
            ),
            batch_size=n_classes_in_parallel,
        )

        new_assignment = jnp.argmin(hartigan_scores)
        carry["assignments"] = carry["assignments"].at[idx].set(new_assignment)

        pred = jnp.array_equal(new_assignment, old_assignment)
        carry["class_populations"] = carry["class_populations"].at[old_assignment].add(-1)
        carry["class_populations"] = carry["class_populations"].at[new_assignment].add(1)

        class_avgs = carry["class_averages"]

        new_cls_avg_add = jax.lax.cond(
            pred,
            lambda _: Class2DAverage(
                lhs=class_avgs.lhs[new_assignment], rhs=class_avgs.rhs[new_assignment]
            ),
            lambda _: _add_sample_to_class_average(
                Class2DAverage(
                    lhs=class_avgs.lhs[new_assignment], rhs=class_avgs.rhs[new_assignment]
                ),
                class2d_data["images_fft"][idx],
                class2d_data["ctfs"][idx],
                opt_angles[new_assignment],
                opt_shifts[new_assignment],
                class2d_data["image_config"],
                rotation_options,
            ),
            None,
        )

        new_class_avg_remove = jax.lax.cond(
            pred,
            lambda _: Class2DAverage(
                lhs=class_avgs.lhs[old_assignment], rhs=class_avgs.rhs[old_assignment]
            ),
            lambda _: _remove_sample_from_class_average(
                Class2DAverage(
                    lhs=class_avgs.lhs[old_assignment], rhs=class_avgs.rhs[old_assignment]
                ),
                class2d_data["images_fft"][idx],
                class2d_data["ctfs"][idx],
                carry["angles"][idx],
                carry["shifts"][idx],
                class2d_data["image_config"],
                rotation_options,
            ),
            None,
        )

        class_avgs = eqx.tree_at(
            lambda x: (x.lhs, x.rhs),
            class_avgs,
            replace=(
                class_avgs.lhs.at[new_assignment].set(new_cls_avg_add.lhs),
                class_avgs.rhs.at[new_assignment].set(new_cls_avg_add.rhs),
            ),
        )

        class_avgs = eqx.tree_at(
            lambda x: (x.lhs, x.rhs),
            class_avgs,
            replace=(
                class_avgs.lhs.at[old_assignment].set(new_class_avg_remove.lhs),
                class_avgs.rhs.at[old_assignment].set(new_class_avg_remove.rhs),
            ),
        )

        carry["class_averages"] = class_avgs
        carry["shifts"] = carry["shifts"].at[idx].set(opt_shifts[new_assignment])
        carry["angles"] = carry["angles"].at[idx].set(opt_angles[new_assignment])

        # carry = averaging_tool(
        #     data=class2d_data,
        #     carry=carry,
        #     centers_rhs=True,
        #     rotation_options=rotation_options,
        #     n_images_in_parallel=1000,
        # )

        return carry

    new_carry = jax.lax.fori_loop(
        lower=0,
        upper=class2d_data["images_fft"].shape[0],
        body_fun=body_fn,
        init_val=class2d_carry,
    )
    return new_carry
