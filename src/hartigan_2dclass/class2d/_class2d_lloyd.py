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
from ._utility_classes import Class2DCarry
from ._utils import convert_class_averages_to_array


class Lloyd2DClass(eqx.Module):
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

        # if whitening_filter is None:
        #     whitening_filter = self.toolbox.compute_whitening_filter(
        #         relion_dataset=relion_dataset,
        #         downsample_box_size=downsample_box_size,
        #         n_images_in_parallel=2000,
        #     )

        print("Running Lloyd's algorithm for 2D classification...")
        phase1_carry, n_iters = _run_2dclass_lloyd_kmeans(
            key=key,
            relion_dataset=relion_dataset,
            subset_indices=images_subset_idx,
            target_box_size=downsample_box_size,
            whitening_filter=whitening_filter,
            toolbox=self.toolbox,
            max_iters=self.max_iters,
            diagnostic_output_dir=diagnostic_output_dir,
        )

        # data = self.toolbox.extract_data(
        #     relion_dataset=relion_dataset,
        #     indices=images_subset_idx,
        #     downsample_box_size=downsample_box_size,
        #     whitening_filter=whitening_filter,
        # )
        # phase1_carry = self.toolbox.average(
        #     data=data,
        #     carry=phase1_carry,
        # )

        print("Computing final class averages and assignments...")
        phase2_carry = compute_final_classes(
            relion_dataset=relion_dataset,
            carry=phase1_carry,
            toolbox=self.toolbox,
            downsample_box_size=downsample_box_size,
            whitening_filter=whitening_filter,
        )

        class_averages_fft = convert_class_averages_to_array(
            phase2_carry["class_averages"],
            # mask=class2d_data["mask"],
        )

        class_averages = cxim.ifftn(class_averages_fft, axes=(-2, -1)).real

        if diagnostic_output_dir is not None:
            plot_class_averages(
                class_averages,
                phase2_carry["assignments"],
                os.path.join(diagnostic_output_dir, "final_class_averages.png"),
                is_fft=False,
                padding_factor=self.toolbox.dataset_preprocessor.padding_factor,
            )
            jnp.savez(
                os.path.join(diagnostic_output_dir, "final_solution.npz"),
                class_averages_rhs=phase2_carry["class_averages"].rhs,
                class_averages_lhs=phase2_carry["class_averages"].lhs,
                assignments=phase2_carry["assignments"],
                angles=phase2_carry["angles"],
                shifts=phase2_carry["shifts"],
                n_iters=n_iters,
            )

        return Class2DSolution(
            class_averages=class_averages,
            assignments=phase2_carry["assignments"],
            angles=phase2_carry["angles"],
            shifts=phase2_carry["shifts"],
            n_iters=jnp.asarray(n_iters),
        )


def linear_schedule(min_value, max_value, iteration, total_iterations):
    t = np.clip(iteration / total_iterations, 0.0, 1.0)
    return max_value + t * (min_value - max_value)


def _run_2dclass_lloyd_kmeans(
    key: PRNGKeyArray,
    relion_dataset: RelionParticleDataset,
    subset_indices,
    target_box_size: int | None,
    whitening_filter: Float[Array, "y_dim x_dim"] | None,
    toolbox: Class2DToolbox,
    *,
    max_iters: int,
    diagnostic_output_dir: str | None,
) -> tuple[Class2DCarry, int]:
    init_resolution = 60.0
    # final_resolution = 6.0

    data = toolbox.extract_data(
        relion_dataset=relion_dataset,
        indices=subset_indices,
        downsample_box_size=32,
        whitening_filter=whitening_filter,
    )

    key_init, key_temp, key_subset = jr.split(key, 3)
    print("Initializing class averages...")
    carry, lp_filter = toolbox.initialize_classes(
        key=key_init, data=data, frequency_cutoff_in_A=1 / init_resolution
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
    print("...done")

    carry = toolbox.assign(
        data=data,
        carry=carry,
        method="lloyd",
        key=key_temp,
        uncertainty=10.0,
    )
    carry = toolbox.average(
        data=data,
        carry=carry,
        centers_rhs=True if toolbox.estimates_shifts else False,
    )

    old_assignments = carry["assignments"].copy()
    n_iters = 0
    current_box_size = 32
    total_particles = len(relion_dataset)
    subset_size = len(subset_indices)

    # all_data = toolbox.extract_data(
    #     relion_dataset=relion_dataset,
    #     indices=np.arange(total_particles),
    #     downsample_box_size=current_box_size,
    #     whitening_filter=whitening_filter,
    # )

    print("Running iterations...")
    for i in tqdm(range(max_iters)):
        n_iters += 1

        key_subset, subkey = jr.split(key_subset)
        subset_indices = jr.choice(
            subkey,
            total_particles,
            (subset_size,),
            replace=False,
        )

        data = toolbox.extract_data(
            relion_dataset=relion_dataset,
            indices=subset_indices,
            downsample_box_size=current_box_size,
            whitening_filter=whitening_filter,
        )

        carry = toolbox.search_angles_and_shifts(
            data=data,
            carry=carry,
        )
        # print(carry["shifts"])
        carry = toolbox.assign(
            data=data,
            carry=carry,
            method="lloyd",
            key=None,
            uncertainty=0.0,
        )

        if i == max_iters // 2:
            current_box_size = 64

            data = toolbox.extract_data(
                relion_dataset=relion_dataset,
                indices=subset_indices,
                downsample_box_size=current_box_size,
                whitening_filter=whitening_filter,
            )

            carry = toolbox.average(
                data=data,
                carry=carry,
                centers_rhs=True if toolbox.estimates_shifts else False,
            )

        else:
            carry = toolbox.average(
                data=data,
                carry=carry,
                centers_rhs=True if toolbox.estimates_shifts else False,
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
                class_averages_lhs=carry["class_averages"].lhs,
                class_averages_rhs=carry["class_averages"].rhs,
                assignments=carry["assignments"],
                angles=carry["angles"],
                shifts=carry["shifts"],
                subset_indices=subset_indices,
            )

        if jnp.all(carry["assignments"] == old_assignments):
            break
        old_assignments = carry["assignments"].copy()
    print("...done")

    data = toolbox.extract_data(
        relion_dataset=relion_dataset,
        indices=subset_indices,
        downsample_box_size=target_box_size,
        whitening_filter=whitening_filter,
    )

    carry = toolbox.average(
        data=data,
        carry=carry,
    )

    return carry, n_iters


# def _run_2dclass_lloyd_kmeans(
#     key: PRNGKeyArray,
#     relion_dataset: RelionParticleDataset,
#     subset_indices,
#     target_box_size: int | None,
#     whitening_filter: Float[Array, "y_dim x_dim"] | None,
#     toolbox: Class2DToolbox,
#     *,
#     max_iters: int,
#     diagnostic_output_dir: str | None,
# ) -> tuple[Class2DCarry, int]:
#     init_resolution = 60.0
#     # final_resolution = 6.0

#     data = toolbox.extract_data(
#         relion_dataset=relion_dataset,
#         indices=subset_indices,
#         downsample_box_size=32,
#         whitening_filter=whitening_filter,
#     )

#     key_init, key_temp = jr.split(key)
#     print("Initializing class averages...")
#     carry, lp_filter = toolbox.initialize_classes(
#         key=key_init, data=data, frequency_cutoff_in_A=1 / init_resolution
#     )

#     if diagnostic_output_dir is not None:
#         class_avgs_as_array = convert_class_averages_to_array(
#             carry["class_averages"],
#             mask=data["mask"],
#             lp_filter=lp_filter,
#         )
#         plot_class_averages(
#             class_avgs_as_array,
#             carry["assignments"],
#             os.path.join(diagnostic_output_dir, "initial_class_averages.png"),
#             padding_factor=toolbox.dataset_preprocessor.padding_factor,
#         )

#     print("Estimating angles for initial classes")
#     carry = toolbox.search_angles_and_shifts(data=data, carry=carry)
#     print("...done")

#     carry = toolbox.assign(
#         data=data,
#         carry=carry,
#         method="lloyd",
#         key=key_temp,
#         uncertainty=10.0,
#     )

#     old_assignments = carry["assignments"].copy()
#     n_iters = 0

#     print("Running iterations...")
#     for i in tqdm(range(max_iters)):
#         n_iters += 1

#         if i == max_iters // 2:
#             data = toolbox.extract_data(
#                 relion_dataset=relion_dataset,
#                 indices=subset_indices,
#                 downsample_box_size=64,
#                 whitening_filter=whitening_filter,
#             )

#         carry = toolbox.average(
#             data=data,
#             carry=carry,
#             centers_rhs=True if toolbox.estimates_shifts else False,
#         )

#         carry = toolbox.search_angles_and_shifts(
#             data=data,
#             carry=carry,
#         )
#         # print(carry["shifts"])
#         carry = toolbox.assign(
#             data=data,
#             carry=carry,
#             method="lloyd",
#             key=None,
#             uncertainty=0.0,
#         )

#         if diagnostic_output_dir is not None:
#             class_avgs_as_array = convert_class_averages_to_array(
#                 carry["class_averages"], mask=data["mask"]
#             )
#             plot_class_averages(
#                 class_avgs_as_array,
#                 carry["assignments"],
#                 os.path.join(diagnostic_output_dir, f"it_{i}_class_averages.png"),
#                 padding_factor=toolbox.dataset_preprocessor.padding_factor,
#             )
#             # save all quantities
#             jnp.savez(
#                 os.path.join(diagnostic_output_dir, f"it_{i}_quantities.npz"),
#                 class_averages_lhs=carry["class_averages"].lhs,
#                 class_averages_rhs=carry["class_averages"].rhs,
#                 assignments=carry["assignments"],
#                 angles=carry["angles"],
#                 shifts=carry["shifts"],
#                 subset_indices=subset_indices,
#             )

#         if jnp.all(carry["assignments"] == old_assignments):
#             break
#         old_assignments = carry["assignments"].copy()
#     print("...done")

#     data = toolbox.extract_data(
#         relion_dataset=relion_dataset,
#         indices=subset_indices,
#         downsample_box_size=target_box_size,
#         whitening_filter=whitening_filter,
#     )

#     carry = toolbox.average(
#         data=data,
#         carry=carry,
#     )

#     return carry, n_iters
