from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float, Int, PRNGKeyArray

from hartigan_2dclass.core import Class2DAverage, Class2DCarry, Class2DData
from hartigan_2dclass.operators import FourierMask, PhaseShiftFFT, RotateFFT

from .._grid_search import LloydHierarchicalSE3Search


class OnlineLloydClassAssignment(eqx.Module):  # BaseClassAssignment):
    """Class for assigning clusters in K-means clustering using Lloyd's algorithm."""

    n_classes: int
    grid_search: LloydHierarchicalSE3Search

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
        return _compute_online_lloyd_assignments(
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

    adj_ctf2 = rotation_op_real.adj_mv(ctf**2)

    # Match the from-scratch averaging tool: the forward model is y = T·CTF·R·μ,
    # so the adjoint applies shift-adjoint first (inner) and rotation-adjoint last
    # (outer). Rotation and translation do NOT commute, so the order matters —
    # swapping them makes the incremental update disagree with a full recompute.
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


@eqx.filter_vmap(in_axes=(None, None, 0, None, None, None, None, None))
def _compute_lloyd_score_per_centroid(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    class_average: Class2DAverage,
    image_config: BasicImageConfig,
    mask: FourierMask,
    grid_search: LloydHierarchicalSE3Search,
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


@eqx.filter_jit
def _compute_online_lloyd_assignments(
    class2d_data: Class2DData,
    class2d_carry: Class2DCarry,
    n_classes: int,
    grid_search: LloydHierarchicalSE3Search,
    rotation_options: dict[str, Any],
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
    averaging_tool,
) -> Class2DCarry:
    def body_fn(idx, carry: Class2DCarry) -> Class2DCarry:
        lloyd_scores, opt_angles, opt_shifts = filter_bmap(
            lambda x: _compute_lloyd_score_per_centroid(
                class2d_data["images_fft"][idx],
                class2d_data["ctfs"][idx],
                x,
                class2d_data["image_config"],
                class2d_data["mask"],
                grid_search,
                rotation_options,
                n_angles_in_parallel,
            ),
            xs=carry["class_averages"],
            batch_size=n_classes_in_parallel,
        )

        new_assignment = jnp.argmin(lloyd_scores)
        carry["assignments"] = carry["assignments"].at[idx].set(new_assignment)
        class_avgs = carry["class_averages"]

        # remove where the sample used to be, using the pose it was added with
        # (indexed by image `idx`, not by the class `old_assignment`)
        old_assignment = carry["assignments"][idx]
        class_avgs = _add_or_remove_sample_from_class_average(
            class_avgs,
            old_assignment,
            jnp.asarray(-1.0),
            class2d_data["images_fft"][idx],
            class2d_data["ctfs"][idx],
            carry["angles"][idx],
            carry["shifts"][idx],
            class2d_data["image_config"],
            rotation_options,
        )

        # add to new class
        class_avgs = _add_or_remove_sample_from_class_average(
            class_avgs,
            new_assignment,
            jnp.asarray(1.0),
            class2d_data["images_fft"][idx],
            class2d_data["ctfs"][idx],
            opt_angles[new_assignment],
            opt_shifts[new_assignment],
            class2d_data["image_config"],
            rotation_options,
        )

        carry["shifts"] = carry["shifts"].at[idx].set(opt_shifts[new_assignment])
        carry["angles"] = carry["angles"].at[idx].set(opt_angles[new_assignment])
        carry["class_populations"] = jnp.bincount(carry["assignments"], length=n_classes)
        carry["class_averages"] = class_avgs

        # carry = averaging_tool(
        #     data=class2d_data,
        #     carry=carry,
        #     centers_rhs=False,
        #     rotation_options=rotation_options,
        #     n_images_in_parallel=100,
        # )

        return carry

    new_carry = jax.lax.fori_loop(
        lower=0,
        upper=class2d_data["images_fft"].shape[0],
        body_fun=body_fn,
        init_val=class2d_carry,
    )
    return new_carry
