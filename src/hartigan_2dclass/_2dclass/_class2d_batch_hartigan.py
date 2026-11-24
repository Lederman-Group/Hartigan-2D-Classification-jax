import os
import pathlib
import shutil

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from cryospax import RelionParticleDataset

# from .._fourier_utils import fftn, ifftn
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
    take_carry_images,
    take_class2d_data,
)


class BatchHartigan2DClass(eqx.Module):
    """Batch Hartigan, assigning images in chunks and re-averaging after each.

    `chunk_size_per_class` sets the chunk to `n_classes * chunk_size_per_class`
    images. It is a stability knob, not a performance one: the Hartigan score is a
    single-point quantity, so assigning a whole batch against fixed averages makes
    every image pile into the lightest class (see
    `_compute_batch_hartigan_assignments`). Chunking bounds how far that can go
    before the averages are recomputed. `chunk_size_per_class=1` is closest to
    online Hartigan; `None` reproduces the unstable single-shot batch.
    """

    max_iters: int
    batch_size_per_class: int | None
    chunk_size_per_class: int | None
    toolbox: Class2DToolbox
    uses_minibatches: bool

    def __init__(
        self,
        max_iters: int,
        toolbox: Class2DToolbox,
        *,
        batch_size_per_class: int | None = None,
        chunk_size_per_class: int | None = None,
        uses_minibatches: bool = False,
    ):
        if uses_minibatches:
            assert batch_size_per_class is not None
            self.batch_size_per_class = batch_size_per_class
        else:
            self.batch_size_per_class = None

        self.chunk_size_per_class = chunk_size_per_class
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

        chunk_size = (
            None
            if self.chunk_size_per_class is None
            else self.toolbox.n_classes * self.chunk_size_per_class
        )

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
                chunk_size=chunk_size,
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
                chunk_size=chunk_size,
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
    chunk_size: int | None,
    diagnostic_output_dir: str | None,
    initial_carry: Class2DCarry | None = None,
    start_iter: int = 0,
) -> tuple[Class2DCarry, int]:
    n_images = len(relion_dataset)

    key_init, key_temp, key_subset = jr.split(key, 3)

    if initial_carry is None:
        print("Initializing class averages...")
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
        carry = toolbox.initialize_classes(
            key=key_init,
            data=retained_data,
            data_indices=retained_indices,
        )

        if diagnostic_output_dir is not None:
            class_avgs_as_array = convert_class_averages_to_array(
                carry["class_averages"],
                mask=retained_data["mask"],
            )
            plot_class_averages(
                class_avgs_as_array,
                carry["assignments"],
                os.path.join(diagnostic_output_dir, "initial_class_averages.png"),
                padding_factor=toolbox.dataset_preprocessor.padding_factor,
            )

        carry = toolbox.assign(
            data=retained_data,
            carry=carry,
            method="b-lloyd",
            key=key_temp,
            uncertainty=10.0,
        )
        carry = toolbox.average(data=retained_data, carry=carry, centers_rhs=True)
    else:
        print("Continuing from a saved checkpoint...")
        # Resume with the checkpoint's own batch, not a fresh one. Its
        # `data_indices` name the particles that were retained and its per-image
        # state is what backs its class averages, so restoring both puts the pool
        # back exactly as the last iteration left it. Drawing a fresh batch and
        # marking it unassigned would leave the pool with no assigned rows, and
        # the first chunk's re-average would then rebuild every class from that
        # one chunk -- any class the chunk happened to miss would be left empty
        # and scored `+inf` for the rest of the run.
        retained_indices = np.asarray(initial_carry["data_indices"])
        if retained_indices.shape[0] != subset_size:
            raise ValueError(
                f"The checkpoint holds a batch of {retained_indices.shape[0]} "
                f"images but this run uses {subset_size}. The pool assumes both "
                f"halves are the same size, so resume with the same "
                f"`batch_size_per_class` the checkpoint was written with."
            )
        retained_data = toolbox.extract_data(
            relion_dataset=relion_dataset,
            indices=retained_indices,
            downsample_box_size=target_box_size,
            whitening_filter=whitening_filter,
        )
        carry = initial_carry

    n_iters = start_iter

    print("Running Hartigan iterations...")
    for _ in tqdm(range(max_iters - start_iter), desc="iter"):
        # --- Draw a new batch, disjoint from the retained one ---------------- #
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
        # The pool is what keeps the classes standing between chunks. Re-averaging
        # over the new batch alone would leave a class emptied by the first chunk
        # with no members, and an empty class is scored `+inf` forever.
        pool_data = concat_class2d_data(retained_data, new_data)
        pool_carry = append_unassigned_images(carry, new_indices, toolbox.n_classes)

        # --- Chunked Hartigan over the new rows only ------------------------- #
        pool_carry = toolbox.assign(
            data=pool_data,
            carry=pool_carry,
            method="b-hartigan",
            image_range=(subset_size, 2 * subset_size),
            chunk_size=chunk_size,
        )

        # --- The new batch becomes the retained batch ------------------------ #
        retained_data = take_class2d_data(pool_data, subset_size, 2 * subset_size)
        carry = take_carry_images(
            pool_carry, subset_size, 2 * subset_size, toolbox.n_classes
        )
        retained_indices = new_indices

        # Average over the new batch alone: the retained batch's poses were fit
        # against the previous iteration's averages, so keeping it in the sum
        # blurs the templates.
        carry = toolbox.average(data=retained_data, carry=carry, centers_rhs=True)

        if diagnostic_output_dir is not None:
            class_avgs_as_array = convert_class_averages_to_array(
                carry["class_averages"], mask=retained_data["mask"]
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
                subset_indices=carry["data_indices"],
                data_indices=carry["data_indices"],
            )
        n_iters += 1

    return carry, n_iters


def _run_2dclass_hartigan_kmeans_nobatch(
    key: PRNGKeyArray,
    relion_dataset: RelionParticleDataset,
    target_box_size: int | None,
    whitening_filter: Float[Array, "y_dim x_dim"] | None,
    toolbox: Class2DToolbox,
    *,
    max_iters: int,
    chunk_size: int | None,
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
        carry = initial_carry
        # `data` holds the whole dataset in order, so that is what the carry's
        # per-image rows line up with regardless of how the checkpoint was made.
        carry["data_indices"] = jnp.arange(n_images, dtype=jnp.int32)

    n_iters = start_iter

    # ordered_indices = jnp.arange(n_images)
    # current_box_size = 32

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

        # Chunked: at most `chunk_size` images move before the averages are
        # recomputed, which is what stops every image from piling into the
        # lightest class. The whole dataset is resident and assigned, so it backs
        # the class averages itself -- no pool is needed here.
        carry = toolbox.assign(
            data=data,
            carry=carry,
            method="b-hartigan",
            chunk_size=chunk_size,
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

        # if jnp.all(carry["assignments"] == old_assignments):
        #     break
        # if i > 1 and jnp.all(carry["assignments"] == old_old_assignments):
        #     break
        # old_old_assignments = old_assignments.copy()
        # old_assignments = carry["assignments"].copy()

    return carry, n_iters
