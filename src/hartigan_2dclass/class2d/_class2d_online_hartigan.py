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


class OnlineHartigan2DClass(eqx.Module):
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

        print("Running Hartigan's algorithm for 2D classification...")
        phase1_carry, n_iters = _run_2dclass_online_hartigan_kmeans(
            key=key,
            relion_dataset=relion_dataset,
            subset_indices=images_subset_idx,
            target_box_size=downsample_box_size,
            whitening_filter=whitening_filter,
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


def _run_2dclass_online_hartigan_kmeans(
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
    # init_resolution = 60.0
    # final_resolution = 6.0

    data = toolbox.extract_data(
        relion_dataset=relion_dataset,
        indices=subset_indices,
        downsample_box_size=32,
        whitening_filter=whitening_filter,
    )

    key_assign, key_init, key_temp, key_subset = jr.split(key, 4)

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

    carry = toolbox.search_angles_and_shifts(data=data, carry=carry)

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

    n_iters = 0

    n_images = data["images_fft"].shape[0]
    current_box_size = 32
    total_particles = len(relion_dataset)
    subset_size = len(subset_indices)

    print("Running MB-Hartigan iterations...")
    for i in tqdm(range(max_iters), desc="Online-Hartigan Iterations"):
        # if i == max_iters // 2:
        #     current_box_size = 64

        #     data = toolbox.extract_data(
        #         relion_dataset=relion_dataset,
        #         indices=subset_indices,
        #         downsample_box_size=current_box_size,
        #         whitening_filter=whitening_filter,
        #     )

        #     carry = toolbox.average(
        #         data=data,
        #         carry=carry,
        #         centers_rhs=True if toolbox.estimates_shifts else False,
        #     )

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

        for j in tqdm(range(0, n_images), desc="Online iteration", leave=False):
            # Compute unbiased averages
            carry_tmp = toolbox.average(
                data=Class2DData(
                    images_fft=jnp.delete(data["images_fft"], j, axis=0),
                    ctfs=jnp.delete(data["ctfs"], j, axis=0),
                    image_config=data["image_config"],
                    mask=data["mask"],
                ),
                carry=Class2DCarry(
                    assignments=jnp.delete(carry["assignments"], j, axis=0),
                    angles=jnp.delete(carry["angles"], j, axis=0),
                    shifts=jnp.delete(carry["shifts"], j, axis=0),
                    class_averages=carry["class_averages"],
                ),
                centers_rhs=True if toolbox.estimates_shifts else False,
            )

            class_avgs_as_array = convert_class_averages_to_array(
                carry["class_averages"], mask=data["mask"]
            )
            plot_class_averages(
                class_avgs_as_array,
                carry["assignments"],
                os.path.join(diagnostic_output_dir, f"online_hartigan_{i}_{j}.png"),
                padding_factor=toolbox.dataset_preprocessor.padding_factor,
            )

            # Align sample to all classes
            carry_single = Class2DCarry(
                assignments=jnp.array([-1]).reshape(1),
                angles=jnp.zeros((1, toolbox.n_classes)),
                shifts=jnp.zeros((1, toolbox.n_classes, 2)),
                class_averages=carry_tmp["class_averages"],
            )

            data_single = Class2DData(
                images_fft=data["images_fft"][j : j + 1],
                ctfs=data["ctfs"][j : j + 1],
                image_config=data["image_config"],
                mask=data["mask"],
            )
            carry_single = toolbox.search_angles_and_shifts(
                data=data_single,
                carry=carry_single,
                removes_sample_influence=False,
            )

            carry_single = toolbox.assign(
                data=data_single,
                carry=carry_single,
                method="hartigan",
                key=None,
                uncertainty=0.0,
            )

            carry = Class2DCarry(
                assignments=carry["assignments"]
                .at[j]
                .set(carry_single["assignments"][0]),
                angles=carry["angles"].at[j].set(carry_single["angles"][0]),
                shifts=carry["shifts"].at[j].set(carry_single["shifts"][0]),
                class_averages=carry["class_averages"],
            )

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
                os.path.join(diagnostic_output_dir, f"online_hartigan_it_{n_iters}.png"),
                padding_factor=toolbox.dataset_preprocessor.padding_factor,
            )
            # save all quantities
            jnp.savez(
                os.path.join(
                    diagnostic_output_dir,
                    f"online_hartigan_it_{n_iters}_quantities.npz",
                ),
                class_averages_rhs=carry["class_averages"].rhs,
                class_averages_lhs=carry["class_averages"].lhs,
                assignments=carry["assignments"],
                angles=carry["angles"],
                shifts=carry["shifts"],
                subset_indices=subset_indices,
            )
        n_iters += 1

        # if jnp.all(carry["assignments"] == old_assignments):
        #     break
        # if i > 1 and jnp.all(carry["assignments"] == old_old_assignments):
        #     break
        # old_old_assignments = old_assignments.copy()
        # old_assignments = carry["assignments"].copy()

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
