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

from hartigan_2dclass.operators import LowpassFilter

from ._base_classes import Class2DSolution
from ._compute_final_classes import compute_final_classes
from ._diagnostic_utils import plot_class_averages
from ._toolbox import Class2DToolbox
from ._utility_classes import Class2DCarry
from ._utils import convert_class_averages_to_array


class MBHartigan2DClass(eqx.Module):
    max_iters: int
    batch_size_per_class: int
    toolbox: Class2DToolbox
    subset_batch_size: int

    def __init__(
        self,
        max_iters: int,
        batch_size_per_class: int,
        toolbox: Class2DToolbox,
        subset_batch_size: int,
    ):
        self.max_iters = max_iters
        self.batch_size_per_class = batch_size_per_class
        self.toolbox = toolbox
        self.subset_batch_size = subset_batch_size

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

        print("Running Hartigan's algorithm for 2D classification...")
        phase1_carry, n_iters = _run_2dclass_mbhartigan_kmeans(
            key=key,
            relion_dataset=relion_dataset,
            subset_indices=images_subset_idx,
            target_box_size=downsample_box_size,
            whitening_filter=whitening_filter,
            toolbox=self.toolbox,
            subset_batch_size=self.subset_batch_size,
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


# ################# Clustering Algorithms ########################


def linear_schedule(min_value, max_value, iteration, total_iterations):
    t = np.clip(iteration / total_iterations, 0.0, 1.0)
    return max_value + t * (min_value - max_value)


def _run_2dclass_mbhartigan_kmeans(
    key: PRNGKeyArray,
    relion_dataset: RelionParticleDataset,
    subset_indices,
    target_box_size: int | None,
    whitening_filter: Float[Array, "y_dim x_dim"] | None,
    toolbox: Class2DToolbox,
    subset_batch_size: int,
    *,
    max_iters: int,
    diagnostic_output_dir: str | None,
) -> tuple[Class2DCarry, int]:
    init_resolution = 60.0
    final_resolution = 6.0

    data = toolbox.extract_data(
        relion_dataset=relion_dataset,
        indices=subset_indices,
        downsample_box_size=target_box_size,
        whitening_filter=whitening_filter,
    )

    key_assign, key_init, key_temp = jr.split(key, 3)

    print("Initializing class averages...")
    carry, lp_filter = toolbox.initialize_classes(
        key=key_init,
        data=data,
    )

    og_images_fft = data["images_fft"].copy()
    data["images_fft"] = data["images_fft"] * lp_filter.get()[None, :, :]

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

    carry = toolbox.search_angles_and_shifts(data=data, carry=carry)

    carry = toolbox.assign(
        data=data,
        carry=carry,
        method="lloyd",
        key=key_temp,
        uncertainty=10.0,
    )

    # old_assignments = carry["assignments"].copy()
    # old_old_assignments = carry["assignments"].copy()
    # n_iters = 0

    # print("Running initial Lloyd iterations...")
    # for i in tqdm(range(20)):
    #     n_iters += 1

    #     carry = toolbox.average(
    #         data=data,
    #         carry=carry,
    #         # centers_rhs=True if toolbox.estimates_shifts else False,
    #         centers_rhs=False,
    #         # centers_rhs=True,
    #     )

    #     carry = toolbox.search_angles_and_shifts(
    #         data=data,
    #         carry=carry,
    #     )
    #     carry = toolbox.assign(
    #         data=data,
    #         carry=carry,
    #         method="lloyd",
    #         key=None,
    #         uncertainty=0.0,
    #     )

    #     if diagnostic_output_dir is not None:
    #         class_avgs_as_array = convert_class_averages_to_array(
    #             carry["class_averages"], mask=data["mask"]
    #         )
    #         plot_class_averages(
    #             class_avgs_as_array,
    #             carry["assignments"],
    #             os.path.join(diagnostic_output_dir, f"lloyd_it_{i}_class_averages.png"),
    #         )
    #         # save all quantities
    #         jnp.savez(
    #             os.path.join(diagnostic_output_dir, f"lloyd_it_{i}_quantities.npz"),
    #             class_averages=class_avgs_as_array,
    #             assignments=carry["assignments"],
    #             angles=carry["angles"],
    #             shifts=carry["shifts"],
    #         )

    #     if jnp.all(carry["assignments"] == old_assignments):
    #         break
    #     old_assignments = carry["assignments"].copy()

    # old_assignments = carry["assignments"].copy()
    # old_old_assignments = carry["assignments"].copy()
    n_iters = 0

    n_images = data["images_fft"].shape[0]
    ordered_indices = jnp.arange(n_images)
    frequency_grid = data["image_config"].get_frequency_grid(physical=True, full=True)
    print("Running MB-Hartigan iterations...")
    for i in tqdm(range(max_iters), desc="MB-Hartigan Iterations"):
        n_iters += 1
        key_assign, subkey = jr.split(key_assign)
        perm_indices = jr.permutation(subkey, ordered_indices)
        curr_resolution = linear_schedule(
            min_value=final_resolution,
            max_value=init_resolution,
            iteration=i,
            total_iterations=max_iters,
        )
        lp_filter = LowpassFilter(
            frequency_grid_in_angstroms_or_pixels=frequency_grid,
            frequency_cutoff=1 / curr_resolution,
            rolloff_width_fraction=0.1,
        )
        data["images_fft"] = og_images_fft * lp_filter.get()[None, :, :]

        iter_c = 0
        for start_idx in tqdm(
            range(0, n_images, subset_batch_size), desc="Batch:", leave=False
        ):
            subset_indices = perm_indices[start_idx : start_idx + subset_batch_size]

            carry = toolbox.average(
                data=data,
                carry=carry,
                # centers_rhs=False,
                centers_rhs=True,
            )

            carry = toolbox.assign(
                data=data,
                carry=carry,
                method="mb-hartigan",
                key=subkey,
                uncertainty=0.0,
                # mb_subset_size=subset_batch_size,
                subset_indices=subset_indices,
            )
            carry = toolbox.search_angles_and_shifts(
                data=data,
                carry=carry,
                removes_sample_influence=True,
            )

            if diagnostic_output_dir is not None:
                class_avgs_as_array = convert_class_averages_to_array(
                    carry["class_averages"], mask=data["mask"]
                )
                plot_class_averages(
                    class_avgs_as_array,
                    carry["assignments"],
                    os.path.join(
                        diagnostic_output_dir, f"mb_hartigan_epoch_{i}_it_{iter_c}.png"
                    ),
                    padding_factor=toolbox.dataset_preprocessor.padding_factor,
                )
                # save all quantities
                jnp.savez(
                    os.path.join(
                        diagnostic_output_dir,
                        f"mb_hartigan_epoch_{i}_it_{iter_c}_quantities.npz",
                    ),
                    class_averages_rhs=carry["class_averages"].rhs,
                    class_averages_lhs=carry["class_averages"].lhs,
                    assignments=carry["assignments"],
                    angles=carry["angles"],
                    shifts=carry["shifts"],
                )
            iter_c += 1

        # if jnp.all(carry["assignments"] == old_assignments):
        #     break
        # if i > 1 and jnp.all(carry["assignments"] == old_old_assignments):
        #     break
        # old_old_assignments = old_assignments.copy()
        # old_assignments = carry["assignments"].copy()

    return carry, n_iters


# def _run_2dclass_mbhartigan_kmeans(
#     key: PRNGKeyArray,
#     data: Class2DData,
#     toolbox: Class2DToolbox,
#     subset_batch_size: int,
#     *,
#     max_iters: int,
#     diagnostic_output_dir: str | None,
# ) -> tuple[Class2DCarry, int]:
#     key_assign, key_init, key_temp = jr.split(key, 3)

#     print("Initializing class averages...")
#     carry, lp_filter = toolbox.initialize_classes(
#         key=key_init,
#         data=data,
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
#         )

#     print("Estimating angles for initial classes")
#     carry = toolbox.search_angles_and_shifts(data=data, carry=carry)

#     carry = toolbox.assign(
#         data=data,
#         carry=carry,
#         method="lloyd",
#         key=key_temp,
#         uncertainty=10.0,
#     )

#     old_assignments = carry["assignments"].copy()
#     old_old_assignments = carry["assignments"].copy()
#     n_iters = 0

#     for i in tqdm(range(max_iters)):
#         n_iters += 1
#         # if toolbox.estimates_shifts:
#         #     carry = toolbox.average(
#         #         data=data,
#         #         carry=carry,
#         #         centers_rhs=True,
#         #     )
#         carry = toolbox.average(
#             data=data,
#             carry=carry,
#             #centers_rhs=False,
#             centers_rhs=True,
#         )

#         key_assign, subkey = jr.split(key_assign)
#         carry = toolbox.assign(
#             data=data,
#             carry=carry,
#             method="mb-hartigan",
#             key=subkey,
#             uncertainty=0.0,
#             mb_subset_size=subset_batch_size,
#         )
#         carry = toolbox.search_angles_and_shifts(
#             data=data,
#             carry=carry,
#         )

#         if diagnostic_output_dir is not None:
#             class_avgs_as_array = convert_class_averages_to_array(
#                 carry["class_averages"], mask=data["mask"]
#             )
#             plot_class_averages(
#                 class_avgs_as_array,
#                 carry["assignments"],
#                 os.path.join(diagnostic_output_dir, f"it_{i}_class_averages.png"),
#             )
#             # save all quantities
#             jnp.savez(
#                 os.path.join(diagnostic_output_dir, f"it_{i}_quantities.npz"),
#                 class_averages=class_avgs_as_array,
#                 assignments=carry["assignments"],
#                 angles=carry["angles"],
#                 shifts=carry["shifts"],
#             )

#         if jnp.all(carry["assignments"] == old_assignments):
#             break
#         if i > 1 and jnp.all(carry["assignments"] == old_old_assignments):
#             break
#         old_old_assignments = old_assignments.copy()
#         old_assignments = carry["assignments"].copy()

#     return carry, n_iters


# def _run_2dclass_mbhartigan_kmeans(
#     key: PRNGKeyArray,
#     data: Class2DData,
#     toolbox: Class2DToolbox,
#     subset_batch_size: int,
#     *,
#     max_iters: int,
#     diagnostic_output_dir: str | None,
# ) -> tuple[Class2DCarry, int]:
#     key_assign, key_init, key_temp = jr.split(key, 3)

#     print("Initializing class averages...")
#     carry, lp_filter = toolbox.initialize_classes(
#         key=key_init,
#         data=data,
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

#     carry = toolbox.search_angles_and_shifts(data=data, carry=carry)

#     carry = toolbox.assign(
#         data=data,
#         carry=carry,
#         method="lloyd",
#         key=key_temp,
#         uncertainty=10.0,
#     )

#     # old_assignments = carry["assignments"].copy()
#     # old_old_assignments = carry["assignments"].copy()
#     # n_iters = 0

#     # print("Running initial Lloyd iterations...")
#     # for i in tqdm(range(20)):
#     #     n_iters += 1

#     #     carry = toolbox.average(
#     #         data=data,
#     #         carry=carry,
#     #         # centers_rhs=True if toolbox.estimates_shifts else False,
#     #         centers_rhs=False,
#     #         # centers_rhs=True,
#     #     )

#     #     carry = toolbox.search_angles_and_shifts(
#     #         data=data,
#     #         carry=carry,
#     #     )
#     #     carry = toolbox.assign(
#     #         data=data,
#     #         carry=carry,
#     #         method="lloyd",
#     #         key=None,
#     #         uncertainty=0.0,
#     #     )

#     #     if diagnostic_output_dir is not None:
#     #         class_avgs_as_array = convert_class_averages_to_array(
#     #             carry["class_averages"], mask=data["mask"]
#     #         )
#     #         plot_class_averages(
#     #             class_avgs_as_array,
#     #             carry["assignments"],
#     #             os.path.join(
# diagnostic_output_dir, f"lloyd_it_{i}_class_averages.png"),
#     #         )
#     #         # save all quantities
#     #         jnp.savez(
#     #             os.path.join(diagnostic_output_dir, f"lloyd_it_{i}_quantities.npz"),
#     #             class_averages=class_avgs_as_array,
#     #             assignments=carry["assignments"],
#     #             angles=carry["angles"],
#     #             shifts=carry["shifts"],
#     #         )

#     #     if jnp.all(carry["assignments"] == old_assignments):
#     #         break
#     #     old_assignments = carry["assignments"].copy()

#     old_assignments = carry["assignments"].copy()
#     old_old_assignments = carry["assignments"].copy()
#     n_iters = 0

#     print("Running MB-Hartigan iterations...")
#     for i in tqdm(range(20)):
#         n_iters += 1
#         # if toolbox.estimates_shifts:
#         #     carry = toolbox.average(
#         #         data=data,
#         #         carry=carry,
#         #         centers_rhs=True,
#         #     )
#         carry = toolbox.average(
#             data=data,
#             carry=carry,
#             #centers_rhs=False,
#             centers_rhs=True,
#         )

#         key_assign, subkey = jr.split(key_assign)
#         carry = toolbox.assign(
#             data=data,
#             carry=carry,
#             method="mb-hartigan",
#             key=subkey,
#             uncertainty=0.0,
#             mb_subset_size=subset_batch_size,
#         )
#         carry = toolbox.search_angles_and_shifts(
#             data=data,
#             carry=carry,
#         )

#         if diagnostic_output_dir is not None:
#             class_avgs_as_array = convert_class_averages_to_array(
#                 carry["class_averages"], mask=data["mask"]
#             )
#             plot_class_averages(
#                 class_avgs_as_array,
#                 carry["assignments"],
#                 os.path.join(
#                     diagnostic_output_dir, f"mb_hartigan_it_{i}_class_averages.png"
#                 ),
#                 padding_factor=toolbox.dataset_preprocessor.padding_factor,
#             )
#             # save all quantities
#             jnp.savez(
#                 os.path.join(
# diagnostic_output_dir, f"mb_hartigan_it_{i}_quantities.npz"),
#                 class_averages=class_avgs_as_array,
#                 assignments=carry["assignments"],
#                 angles=carry["angles"],
#                 shifts=carry["shifts"],
#             )

#         if jnp.all(carry["assignments"] == old_assignments):
#             break
#         if i > 1 and jnp.all(carry["assignments"] == old_old_assignments):
#             break
#         old_old_assignments = old_assignments.copy()
#         old_assignments = carry["assignments"].copy()

#     return carry, n_iters
