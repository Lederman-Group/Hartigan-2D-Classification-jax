import os
import pathlib
import shutil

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
    append_unassigned_images,
    concat_class2d_data,
    load_carry_from_checkpoint,
    restart_carry_for_subset,
    take_carry_images,
    take_class2d_data,
)


class Hartigan2DClass(eqx.Module):
    max_iters: int
    batch_size_per_class: int | None
    toolbox: Class2DToolbox
    uses_minibatches: bool
    n_inner_iters: int

    def __init__(
        self,
        max_iters: int,
        toolbox: Class2DToolbox,
        *,
        batch_size_per_class: int | None = None,
        uses_minibatches: bool = False,
        n_inner_iters: int = 0,
    ):
        if uses_minibatches:
            assert batch_size_per_class is not None
            self.batch_size_per_class = batch_size_per_class
        else:
            self.batch_size_per_class = None

        self.toolbox = toolbox
        self.max_iters = max_iters
        self.uses_minibatches = uses_minibatches
        self.n_inner_iters = n_inner_iters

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
            # The pool holds two batches drawn without overlap, so a batch can
            # be at most half the dataset.
            max_subset_size = len(relion_dataset) // 2
            if subset_size > max_subset_size:
                print(
                    f"Capping the minibatch at {max_subset_size} images "
                    f"(requested {subset_size}): the pool holds two "
                    f"non-overlapping batches, so a batch cannot exceed half of "
                    f"the {len(relion_dataset)}-image dataset."
                )
                subset_size = max_subset_size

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
                n_inner_iters=self.n_inner_iters,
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

        class_averages = jnp.fft.irfftn(class_averages_fft, axes=(-2, -1)).real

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
    n_inner_iters: int = 0,
) -> tuple[Class2DCarry, int]:
    """Online Hartigan over minibatches, keeping the previous batch as context.

    Each iteration holds a pool of two batches: the one processed last iteration
    (assigned, and backing the current class averages) and a freshly drawn one
    appended as unassigned rows. The sweep walks only the new rows, so each new
    sample answers Hartigan's question -- given everything already clustered,
    where does this one belong? -- and is folded into the pool before the next
    sample is considered. Afterwards the new half becomes the retained batch and
    the old half is dropped.

    The class averages an iteration ends with are a sum over the new batch only.
    The retained batch anchors the assignment decisions during the sweep, but its
    poses were fit against the previous iteration's averages, so including it in
    the final sum would blur the templates. That also keeps the loop's invariant
    simple: the averages entering a sweep are always the sum over the pool's
    assigned rows, which are exactly the retained batch.
    """
    n_images = len(relion_dataset)
    n_classes = toolbox.n_classes

    key_init, key_temp, key_subset = jr.split(key, 3)

    # --- Seed the retained batch -------------------------------------------- #
    key_subset, subkey = jr.split(key_subset)
    retained_indices = np.asarray(
        jr.choice(subkey, n_images, (subset_size,), replace=False)
    )
    retained_data = toolbox.extract_data(
        relion_dataset=relion_dataset,
        indices=retained_indices,
        downsample_box_size=target_box_size,
        whitening_filter=whitening_filter,
    )

    if initial_carry is None:
        print("Initializing class averages...")
        retained_carry = toolbox.initialize_classes(
            key=key_init,
            data=retained_data,
            data_indices=retained_indices,
        )

        if diagnostic_output_dir is not None:
            class_avgs_as_array = convert_class_averages_to_array(
                retained_carry["class_averages"],
                mask=retained_data["mask"],
            )
            plot_class_averages(
                class_avgs_as_array,
                retained_carry["assignments"],
                os.path.join(diagnostic_output_dir, "initial_class_averages.png"),
                padding_factor=toolbox.dataset_preprocessor.padding_factor,
            )
    else:
        print("Continuing from a saved checkpoint...")
        retained_carry = restart_carry_for_subset(
            initial_carry["class_averages"], retained_indices, n_classes
        )

    # Whether the class averages came from a random initialization or a
    # checkpoint, the retained batch needs assignments and poses that actually
    # back them: the sweep's `update_class` recomputes each class as a sum over
    # the pool, so anything not represented in the pool would be discarded. One
    # `b-lloyd` pass seeds that state and the re-average makes lhs/rhs a
    # from-scratch sum over it. This is the only batched assignment in the run.
    retained_carry = toolbox.assign(
        data=retained_data,
        carry=retained_carry,
        method="b-lloyd",
        key=key_temp,
        uncertainty=10.0,
    )
    retained_carry = toolbox.average(
        data=retained_data, carry=retained_carry, centers_rhs=True
    )

    n_iters = start_iter
    print("Running Hartigan iterations...")
    # No convergence check: every iteration holds a different pool, so comparing
    # per-image state against the previous iteration compares different particles.
    for _ in tqdm(range(max_iters - start_iter), desc="iter"):
        # --- Draw a new batch, disjoint from the retained one ---------------- #
        # Sampling from the complement keeps an image from sitting in the pool
        # twice, which would double-count it and let it be scored against itself.
        key_subset, subkey = jr.split(key_subset)
        available = np.setdiff1d(np.arange(n_images), retained_indices)
        new_indices = np.asarray(
            jr.choice(subkey, available, (subset_size,), replace=False)
        )
        new_data = toolbox.extract_data(
            relion_dataset=relion_dataset,
            indices=new_indices,
            downsample_box_size=target_box_size,
            whitening_filter=whitening_filter,
        )

        # --- Build the pool: retained (assigned) ++ new (unassigned) --------- #
        pool_data = concat_class2d_data(retained_data, new_data)
        pool_carry = append_unassigned_images(retained_carry, new_indices, n_classes)

        # No re-average is needed here: `retained_carry`'s class averages are
        # already the sum over the retained batch at its stored poses (that is what
        # the end-of-iteration average below computes), and the retained rows are
        # exactly the pool's assigned rows. The batch dropped last iteration is
        # gone from both the pool and the averages.

        # --- Hartigan over the new rows only -------------------------------- #
        pool_carry = toolbox.assign(
            data=pool_data,
            carry=pool_carry,
            method="on-hartigan",
            image_range=(subset_size, 2 * subset_size),
        )

        # --- The new batch becomes the retained batch ----------------------- #
        retained_data = take_class2d_data(pool_data, subset_size, 2 * subset_size)
        retained_carry = take_carry_images(
            pool_carry, subset_size, 2 * subset_size, n_classes
        )
        retained_indices = new_indices

        # Re-average over the new batch ALONE. The retained batch's poses were fit
        # against the previous iteration's class averages, so leaving it in the sum
        # blurs the templates -- its job was to make the Hartigan question
        # well-posed during the sweep, not to define the templates.
        retained_carry = toolbox.average(
            data=retained_data, carry=retained_carry, centers_rhs=True
        )

        # # --- Optional inner Hartigan passes over the new batch alone -------- #
        # for _ in range(n_inner_iters):
        #     retained_carry = toolbox.assign(
        #         data=retained_data, carry=retained_carry, method="on-hartigan"
        #     )
        #     retained_carry = toolbox.average(
        #         data=retained_data, carry=retained_carry, centers_rhs=True
        #     )

        if diagnostic_output_dir is not None:
            class_avgs_as_array = convert_class_averages_to_array(
                retained_carry["class_averages"], mask=retained_data["mask"]
            )
            plot_class_averages(
                class_avgs_as_array,
                retained_carry["assignments"],
                os.path.join(diagnostic_output_dir, f"hartigan_it_{n_iters}.png"),
                padding_factor=toolbox.dataset_preprocessor.padding_factor,
            )
            # save all quantities
            jnp.savez(
                os.path.join(
                    diagnostic_output_dir,
                    f"hartigan_it_{n_iters}_quantities.npz",
                ),
                class_averages_rhs=retained_carry["class_averages"].rhs,
                class_averages_lhs=retained_carry["class_averages"].lhs,
                assignments=retained_carry["assignments"],
                angles=retained_carry["angles"],
                shifts=retained_carry["shifts"],
                subset_indices=retained_carry["data_indices"],
                data_indices=retained_carry["data_indices"],
            )
        n_iters += 1

    return retained_carry, n_iters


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
