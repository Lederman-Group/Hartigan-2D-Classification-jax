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
from ._utils import (
    load_carry_from_checkpoint,
    restart_carry_for_subset,
)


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
        continue_from: str | None = None,
        start_iter: int = 0,
    ) -> Class2DSolution:
        # Load the restart checkpoint before touching the output directory, since
        # `continue_from` may point at a file inside it.
        initial_carry = (
            load_carry_from_checkpoint(continue_from, self.toolbox.n_classes)
            if continue_from is not None
            else None
        )

        # Check if diagnostic output dir exists, if not create it. On a fresh run
        # (start_iter == 0) wipe it; when resuming, keep the existing checkpoints
        # and append to them.
        if diagnostic_output_dir is not None:
            if start_iter == 0 and pathlib.Path(diagnostic_output_dir).exists():
                shutil.rmtree(diagnostic_output_dir)
            pathlib.Path(diagnostic_output_dir).mkdir(parents=True, exist_ok=True)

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
                initial_carry=initial_carry,
                start_iter=start_iter,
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
                initial_carry=initial_carry,
                start_iter=start_iter,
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
                data_indices=phase2_carry["data_indices"],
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
    initial_carry: Class2DCarry | None = None,
    start_iter: int = 0,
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

    if initial_carry is None:
        print("Initializing class averages...")
        carry = toolbox.initialize_classes(
            key=key_init,
            data=data,
            data_indices=subset_indices,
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
    else:
        print("Continuing from a saved checkpoint...")
        carry = restart_carry_for_subset(
            initial_carry["class_averages"], subset_indices, toolbox.n_classes
        )

    n_iters = start_iter

    # ordered_indices = jnp.arange(n_images)
    # current_box_size = 32
    old_assignments = carry["assignments"].copy()
    old_shifts = carry["shifts"].copy()
    old_angles = carry["angles"].copy()
    print("Running Hartigan iterations...")
    for i in tqdm(range(max_iters - start_iter), desc="iter"):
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
        # old_subset_indices = subset_indices.copy()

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

        # Restore the state of images that also appeared in the previous subset;
        # genuinely new images start unassigned (see carry_over_subset_state).
        # carry = carry_over_subset_state(
        #     carry,
        #     old_subset_indices=old_subset_indices,
        #     new_subset_indices=subset_indices,
        #     n_images=n_images,
        #     n_classes=toolbox.n_classes,
        # )

        # carry["assignments"] = jnp.full((subset_size,), -1, dtype=jnp.int32)
        # `data` was re-extracted for a new subset, so the carry's per-image rows
        # now refer to those particles.
        carry["data_indices"] = jnp.asarray(subset_indices, dtype=jnp.int32)

        carry = toolbox.assign(
            data=data,
            carry=carry,
            method="b-lloyd",
        )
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
                data_indices=carry["data_indices"],
            )
        n_iters += 1

        if (
            jnp.all(carry["assignments"] == old_assignments)
            and jnp.allclose(carry["shifts"], old_shifts)
            and jnp.allclose(carry["angles"], old_angles)
        ):
            break
        old_assignments = carry["assignments"].copy()
        old_shifts = carry["shifts"].copy()
        old_angles = carry["angles"].copy()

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
    initial_carry: Class2DCarry | None = None,
    start_iter: int = 0,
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

    if initial_carry is None:
        print("Initializing class averages...")
        carry = toolbox.initialize_classes(
            key=key_init,
            data=data,
            data_indices=np.arange(n_images),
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
            jnp.savez(
                os.path.join(diagnostic_output_dir, "initial_quantities.npz"),
                class_averages_lhs=carry["class_averages"].lhs,
                class_averages_rhs=carry["class_averages"].rhs,
                assignments=carry["assignments"],
                angles=carry["angles"],
                shifts=carry["shifts"],
                subset_indices=np.arange(n_images),
                data_indices=carry["data_indices"],
            )

        # carry = toolbox.assign(
        #     data=data,
        #     carry=carry,
        #     method="b-lloyd",
        #     key=key_temp,
        #     uncertainty=10.0,
        # )
        # carry = toolbox.average(data=data, carry=carry, centers_rhs=True)
    else:
        print("Continuing from a saved checkpoint...")
        carry = initial_carry
        # `data` holds the whole dataset in order, so that is what the carry's
        # per-image rows line up with regardless of how the checkpoint was made.
        carry["data_indices"] = jnp.arange(n_images, dtype=jnp.int32)

    n_iters = start_iter

    # ordered_indices = jnp.arange(n_images)
    # current_box_size = 32

    old_assignments = carry["assignments"].copy()
    old_shifts = carry["shifts"].copy()
    old_angles = carry["angles"].copy()
    print("Running Hartigan iterations...")
    for i in tqdm(range(max_iters - start_iter), desc="iter"):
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
                data_indices=carry["data_indices"],
            )
        n_iters += 1

        if (
            jnp.all(carry["assignments"] == old_assignments)
            and jnp.allclose(carry["shifts"], old_shifts)
            and jnp.allclose(carry["angles"], old_angles)
        ):
            break
        old_assignments = carry["assignments"].copy()
        old_shifts = carry["shifts"].copy()
        old_angles = carry["angles"].copy()

        # if jnp.all(carry["assignments"] == old_assignments):
        #     break
        # if i > 1 and jnp.all(carry["assignments"] == old_old_assignments):
        #     break
        # old_old_assignments = old_assignments.copy()
        # old_assignments = carry["assignments"].copy()

    return carry, n_iters
