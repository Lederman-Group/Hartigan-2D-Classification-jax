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

from hartigan_2dclass.core import Class2DCarry

from .._2dclass_util import (
    Class2DToolbox,
    convert_class_averages_to_array,
    plot_class_averages,
)
from ._base_classes import Class2DSolution
from ._compute_final_classes import compute_final_classes


class Hartigan2DClass(eqx.Module):
    max_iters: int
    batch_size_per_class: int | None
    toolbox: Class2DToolbox
    uses_minibatches: bool

    def __init__(
        self,
        max_iters: int,
        toolbox: Class2DToolbox,
        *,
        batch_size_per_class: int | None = None,
        uses_minibatches: bool = False,
    ):
        if uses_minibatches:
            assert batch_size_per_class is not None
            self.batch_size_per_class = batch_size_per_class
        else:
            self.batch_size_per_class = None

        self.toolbox = toolbox
        self.max_iters = max_iters
        self.uses_minibatches = uses_minibatches

    def fit(
        self,
        key: PRNGKeyArray,
        relion_dataset: RelionParticleDataset,
        downsample_box_size: int | None,
        whitening_filter: Float[Array, "y_dim x_dim"] | None = None,
        *,
        diagnostic_output_dir: str | None = None,
    ) -> Class2DSolution:
        # Check if diagnostic output dir exists, if not create it
        if diagnostic_output_dir is not None:
            # delete if it exists
            if pathlib.Path(diagnostic_output_dir).exists():
                shutil.rmtree(diagnostic_output_dir)
            pathlib.Path(diagnostic_output_dir).mkdir(parents=True, exist_ok=False)

        print("Running Hartigan's algorithm for 2D classification...")
        if self.uses_minibatches:
            assert self.batch_size_per_class is not None
            subset_size = self.toolbox.n_classes * self.batch_size_per_class
            subset_size = min(subset_size, len(relion_dataset))

            phase1_carry, n_iters = _run_2dclass_hartigan_kmeans_minibatch(
                key=key,
                relion_dataset=relion_dataset,
                subset_size=subset_size,
                target_box_size=downsample_box_size,
                whitening_filter=whitening_filter,
                toolbox=self.toolbox,
                max_iters=self.max_iters,
                diagnostic_output_dir=diagnostic_output_dir,
            )
        else:
            phase1_carry, n_iters = _run_2dclass_hartigan_kmeans_nobatch(
                key=key,
                relion_dataset=relion_dataset,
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


def _run_2dclass_hartigan_kmeans_minibatch(
    key: PRNGKeyArray,
    relion_dataset: RelionParticleDataset,
    subset_size: int,
    target_box_size: int | None,
    whitening_filter: Float[Array, "y_dim x_dim"] | None,
    toolbox: Class2DToolbox,
    *,
    max_iters: int,
    diagnostic_output_dir: str | None,
) -> tuple[Class2DCarry, int]:
    n_images = len(relion_dataset)

    key_assign, key_init, key_temp, key_subset = jr.split(key, 4)
    key_subset, subkey = jr.split(key_subset)
    subset_indices = jr.choice(subkey, n_images, (subset_size,), replace=False)

    print(subset_indices.shape)

    data = toolbox.extract_data(
        relion_dataset=relion_dataset,
        indices=subset_indices,
        # downsample_box_size=32,
        downsample_box_size=target_box_size,
        whitening_filter=whitening_filter,
    )

    print("Initializing class averages...")
    carry = toolbox.initialize_classes(
        key=key_init,
        data=data,
    )

    if diagnostic_output_dir is not None:
        class_avgs_as_array = convert_class_averages_to_array(
            carry["class_averages"],
            mask=data["mask"],
        )
        plot_class_averages(
            class_avgs_as_array,
            carry["assignments"],
            os.path.join(diagnostic_output_dir, "initial_class_averages.png"),
            padding_factor=toolbox.dataset_preprocessor.padding_factor,
        )

    carry = toolbox.assign(
        data=data,
        carry=carry,
        method="b-lloyd",
        key=key_temp,
        uncertainty=10.0,
    )
    carry = toolbox.average(data=data, carry=carry, centers_rhs=True)

    n_iters = 0

    # ordered_indices = jnp.arange(n_images)
    # current_box_size = 32

    print("Running Hartigan iterations...")
    for i in tqdm(range(max_iters), desc="iter"):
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
            n_images,
            (subset_size,),
            replace=False,
        )

        # print("extracting data...")
        data = toolbox.extract_data(
            relion_dataset=relion_dataset,
            indices=subset_indices,
            # downsample_box_size=current_box_size,
            downsample_box_size=target_box_size,
            whitening_filter=whitening_filter,
        )

        # print("Running Lloyd's assignment...")
        carry = toolbox.assign(
            data=data,
            carry=carry,
            method="b-lloyd",
        )

        # print("Averaging class averages...")
        carry = toolbox.average(data=data, carry=carry, centers_rhs=True)

        # print("Running Hartigan's assignment...")
        carry = toolbox.assign(
            data=data,
            carry=carry,
            method="on-hartigan",
        )

        # print(carry["angles"], carry["shifts"])

        # print("Averaging class averages...")
        carry = toolbox.average(data=data, carry=carry, centers_rhs=True)

        if diagnostic_output_dir is not None:
            class_avgs_as_array = convert_class_averages_to_array(
                carry["class_averages"], mask=data["mask"]
            )
            plot_class_averages(
                class_avgs_as_array,
                carry["assignments"],
                os.path.join(diagnostic_output_dir, f"hartigan_it_{n_iters}.png"),
                padding_factor=toolbox.dataset_preprocessor.padding_factor,
            )
            # save all quantities
            jnp.savez(
                os.path.join(
                    diagnostic_output_dir,
                    f"hartigan_it_{n_iters}_quantities.npz",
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

    return carry, n_iters


def _run_2dclass_hartigan_kmeans_nobatch(
    key: PRNGKeyArray,
    relion_dataset: RelionParticleDataset,
    target_box_size: int | None,
    whitening_filter: Float[Array, "y_dim x_dim"] | None,
    toolbox: Class2DToolbox,
    *,
    max_iters: int,
    diagnostic_output_dir: str | None,
) -> tuple[Class2DCarry, int]:
    n_images = len(relion_dataset)

    key_init, key_temp = jr.split(key, 2)

    data = toolbox.extract_data(
        relion_dataset=relion_dataset,
        indices=np.arange(n_images),
        # downsample_box_size=32,
        downsample_box_size=target_box_size,
        whitening_filter=whitening_filter,
    )

    print("Initializing class averages...")
    carry = toolbox.initialize_classes(
        key=key_init,
        data=data,
    )

    if diagnostic_output_dir is not None:
        class_avgs_as_array = convert_class_averages_to_array(
            carry["class_averages"],
            mask=data["mask"],
        )
        plot_class_averages(
            class_avgs_as_array,
            carry["assignments"],
            os.path.join(diagnostic_output_dir, "initial_class_averages.png"),
            padding_factor=toolbox.dataset_preprocessor.padding_factor,
        )

    # carry = toolbox.assign(
    #     data=data,
    #     carry=carry,
    #     method="b-lloyd",
    #     key=key_temp,
    #     uncertainty=10.0,
    # )
    # carry = toolbox.average(data=data, carry=carry, centers_rhs=True)

    n_iters = 0

    # ordered_indices = jnp.arange(n_images)
    # current_box_size = 32

    print("Running Hartigan iterations...")
    for i in tqdm(range(max_iters), desc="iter"):
        # if i == max_iters // 2:
        #     current_box_size = 64

        #     data = toolbox.extract_data(
        #         relion_dataset=relion_dataset,
        #         indices=np.arange(n_images),
        #         downsample_box_size=current_box_size,
        #         whitening_filter=whitening_filter,
        #     )

        #     carry = toolbox.average(
        #         data=data,
        #         carry=carry,
        #         centers_rhs=True if toolbox.estimates_shifts else False,
        #     )

        carry = toolbox.assign(
            data=data,
            carry=carry,
            method="on-hartigan",
        )
        carry = toolbox.average(data=data, carry=carry, centers_rhs=True)

        if diagnostic_output_dir is not None:
            class_avgs_as_array = convert_class_averages_to_array(
                carry["class_averages"], mask=data["mask"]
            )
            plot_class_averages(
                class_avgs_as_array,
                carry["assignments"],
                os.path.join(diagnostic_output_dir, f"hartigan_it_{n_iters}.png"),
                padding_factor=toolbox.dataset_preprocessor.padding_factor,
            )
            # save all quantities
            jnp.savez(
                os.path.join(
                    diagnostic_output_dir,
                    f"hartigan_it_{n_iters}_quantities.npz",
                ),
                class_averages_rhs=carry["class_averages"].rhs,
                class_averages_lhs=carry["class_averages"].lhs,
                assignments=carry["assignments"],
                angles=carry["angles"],
                shifts=carry["shifts"],
                subset_indices=np.arange(n_images),
            )
        n_iters += 1

        # if jnp.all(carry["assignments"] == old_assignments):
        #     break
        # if i > 1 and jnp.all(carry["assignments"] == old_old_assignments):
        #     break
        # old_old_assignments = old_assignments.copy()
        # old_assignments = carry["assignments"].copy()

    return carry, n_iters
