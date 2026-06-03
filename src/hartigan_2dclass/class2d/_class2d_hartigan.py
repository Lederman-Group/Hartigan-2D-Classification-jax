import os
import pathlib
import shutil

import cryojax.ndimage as cxim
import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from cryospax import RelionParticleDataset
from jaxtyping import Array, Float, PRNGKeyArray
from tqdm import tqdm

from ._base_classes import Class2DSolution
from ._compute_final_classes import compute_final_classes
from ._diagnostic_utils import plot_class_averages
from ._toolbox import Class2DToolbox
from ._utility_classes import Class2DCarry, Class2DData
from ._utils import convert_class_averages_to_array


# @eqx.filter_jit
# @eqx.filter_vmap(in_axes=(0, 0, 0, 0, None, None, None, None))
# @eqx.filter_vmap(in_axes=(None, None, None, 0, 0, 0, None, None))
# def vmaped_angle_search_with_ctf_hart(
#     image: Complex[Array, " y_dim x_dim"],
#     ctf: Float[Array, " y_dim x_dim"],
#     assignment: Int[Array, ""],
#     angle: Float[Array, ""],
#     class_average: Class2DAveraging,
#     class_idx: Int[Array, ""],
#     se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
#     mask: FourierMask,
# ) -> Float[Array, ""]:
#     mult_fact = jax.lax.cond(
#         class_idx != assignment,
#         lambda _: 0.0,
#         lambda _: -1.0,
#         operand=None,
#     )
#     rotation_op = RotateFFT(angle, se3_grid_search.frequency_grid, dtype=image.dtype)
#     adj_ctf2 = _compute_mv(angle, jnp.abs(ctf) ** 2, se3_grid_search.frequency_grid)

#     pert_class_avg = Class2DAverage(
#         lhs=class_average.lhs + mult_fact * adj_ctf2,
#         rhs=class_average.rhs + mult_fact * rotation_op.adj_mv(ctf * image),
#     ).get(mask)

#     return se3_grid_search.search(image, pert_class_avg, ctf)


class Hartigan2DClass(eqx.Module):
    max_iters: int
    batch_size_per_class: int
    toolbox: Class2DToolbox

    def __init__(
        self,
        max_iters: int,
        batch_size_per_class: int,
        toolbox: Class2DToolbox,
    ):
        self.max_iters = max_iters
        self.batch_size_per_class = batch_size_per_class
        self.toolbox = toolbox

    def fit(
        self,
        key: PRNGKeyArray,
        relion_dataset: RelionParticleDataset,
        downsample_box_size: int | None,
        whitening_filter: Float[Array, "y_dim x_dim"] | None = None,
        *,
        diagnostic_output_dir: str | None = None,
    ) -> Class2DSolution:
        key, key_data = jr.split(key)
        n_images = len(relion_dataset)

        # Check if diagnostic output dir exists, if not create it
        if diagnostic_output_dir is not None:
            # delete if it exists
            if pathlib.Path(diagnostic_output_dir).exists():
                shutil.rmtree(diagnostic_output_dir)
            pathlib.Path(diagnostic_output_dir).mkdir(parents=True, exist_ok=False)

        subset_size = self.toolbox.n_classes * self.batch_size_per_class
        if subset_size < n_images:
            images_subset_idx = np.asarray(
                jr.choice(
                    key_data,
                    n_images,
                    (subset_size,),
                    replace=False,
                )
            )
        else:
            images_subset_idx = np.arange(n_images)

        if whitening_filter is None:
            whitening_filter = self.toolbox.compute_whitening_filter(
                relion_dataset=relion_dataset,
                downsample_box_size=downsample_box_size,
                n_images_in_parallel=2000,
            )

        class2d_data = self.toolbox.extract_data(
            relion_dataset=relion_dataset,
            indices=images_subset_idx,
            downsample_box_size=downsample_box_size,
            whitening_filter=whitening_filter,
        )

        print("Running Hartigan's algorithm for 2D classification...")
        phase1_carry, n_iters = _run_2dclass_hartigan_kmeans(
            key=key,
            data=class2d_data,
            toolbox=self.toolbox,
            max_iters=self.max_iters,
            diagnostic_output_dir=diagnostic_output_dir,
        )

        print("Computing final class averages and assignments...")
        phase2_carry = compute_final_classes(
            relion_dataset=relion_dataset,
            carry=phase1_carry,
            toolbox=self.toolbox,
            downsample_box_size=downsample_box_size,
            whitening_filter=whitening_filter,
        )

        class_averages_fft = convert_class_averages_to_array(
            phase2_carry.class_averages,
            mask=class2d_data.mask,
        )

        class_averages = cxim.ifftn(class_averages_fft, axes=(-2, -1)).real

        if diagnostic_output_dir is not None:
            plot_class_averages(
                class_averages,
                phase2_carry.assignments,
                os.path.join(diagnostic_output_dir, "final_class_averages.png"),
                is_fft=False,
                padding_factor=self.toolbox.dataset_preprocessor.padding_factor,
            )
            jnp.savez(
                os.path.join(diagnostic_output_dir, "final_solution.npz"),
                class_averages=class_averages_fft,
                assignments=phase2_carry.assignments,
                angles=phase2_carry.angles,
                shifts=phase2_carry.shifts,
                n_iters=n_iters,
            )

        return Class2DSolution(
            class_averages=class_averages,
            assignments=phase2_carry.assignments,
            angles=phase2_carry.angles,
            shifts=phase2_carry.shifts,
            n_iters=jnp.asarray(n_iters),
        )


# ################# Clustering Algorithms ########################


def _run_2dclass_hartigan_kmeans(
    key: PRNGKeyArray,
    data: Class2DData,
    toolbox: Class2DToolbox,
    *,
    max_iters: int,
    diagnostic_output_dir: str | None,
) -> tuple[Class2DCarry, int]:
    key_init, key_temp = jr.split(key)
    print("Initializing class averages...")
    carry, lp_filter = toolbox.initialize_classes(
        key=key_init,
        data=data,
    )

    if diagnostic_output_dir is not None:
        class_avgs_as_array = convert_class_averages_to_array(
            carry["class_averages"],
            mask=data["mask"],
            lp_filter=lp_filter,
        )
        plot_class_averages(
            class_avgs_as_array,
            carry["assignments"],
            os.path.join(diagnostic_output_dir, "initial_class_averages.png"),
            padding_factor=toolbox.dataset_preprocessor.padding_factor,
        )

    print("Estimating angles for initial classes")
    carry = toolbox.search_angles_and_shifts(data=data, carry=carry)

    carry = toolbox.assign(
        data=data,
        carry=carry,
        method="lloyd",
        key=key_temp,
        uncertainty=10.0,
    )

    old_assignments = carry["assignments"].copy()
    old_old_assignments = carry["assignments"].copy()
    n_iters = 0

    for i in tqdm(range(max_iters)):
        n_iters += 1

        if toolbox.estimates_shifts:
            carry = toolbox.average(
                data=data,
                carry=carry,
                centers_rhs=True,
            )
        carry = toolbox.average(
            data=data,
            carry=carry,
            centers_rhs=False,
        )

        carry = toolbox.assign(
            data=data,
            carry=carry,
            method="hartigan",
            key=None,
            uncertainty=0.0,
        )
        carry = toolbox.search_angles_and_shifts(
            data=data,
            carry=carry,
        )
        if diagnostic_output_dir is not None:
            class_avgs_as_array = convert_class_averages_to_array(
                carry["class_averages"], mask=data["mask"]
            )
            plot_class_averages(
                class_avgs_as_array,
                carry["assignments"],
                os.path.join(diagnostic_output_dir, f"it_{i}_class_averages.png"),
                padding_factor=toolbox.dataset_preprocessor.padding_factor,
            )
            # save all quantities
            jnp.savez(
                os.path.join(diagnostic_output_dir, f"it_{i}_quantities.npz"),
                class_averages=class_avgs_as_array,
                assignments=carry["assignments"],
                angles=carry["angles"],
                shifts=carry["shifts"],
            )

        if jnp.all(carry["assignments"] == old_assignments):
            break
        if i > 1 and jnp.all(carry["assignments"] == old_old_assignments):
            break
        old_old_assignments = old_assignments.copy()
        old_assignments = carry["assignments"].copy()

    return carry, n_iters
