import pathlib

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Int

from hartigan_2dclass.core import Class2DAverage, Class2DCarry


# Keys written by the per-iteration `it_{i}_quantities.npz` / `final_solution.npz`
# checkpoints saved during a fit.
_REQUIRED_CHECKPOINT_KEYS = (
    "class_averages_lhs",
    "class_averages_rhs",
    "assignments",
    "angles",
    "shifts",
)


def load_carry_from_checkpoint(path: str | pathlib.Path, n_classes: int) -> Class2DCarry:
    """Rebuild a ``Class2DCarry`` from a saved ``*_quantities.npz`` checkpoint.

    These checkpoints store everything needed to restart a run: the class
    averages (``lhs``/``rhs``) plus the per-image ``assignments``, ``angles`` and
    ``shifts``. ``class_populations`` is not stored -- it is recomputed here from
    the assignments (a ``-1`` assignment counts toward nothing).

    ``data_indices`` (which dataset particle each row refers to) is read from the
    ``data_indices`` key, falling back to the older ``subset_indices`` name.
    Checkpoints predating both are assumed to cover the dataset in order.
    """
    with np.load(path) as data:
        missing = [k for k in _REQUIRED_CHECKPOINT_KEYS if k not in data]
        if missing:
            raise KeyError(
                f"Checkpoint {path} is missing required keys {missing}. "
                f"Expected a *_quantities.npz saved by a previous fit."
            )
        class_averages = Class2DAverage(
            lhs=jnp.asarray(data["class_averages_lhs"]),
            rhs=jnp.asarray(data["class_averages_rhs"]),
        )
        assignments = jnp.asarray(data["assignments"])
        angles = jnp.asarray(data["angles"])
        shifts = jnp.asarray(data["shifts"])

        for key in ("data_indices", "subset_indices"):
            if key in data:
                data_indices = jnp.asarray(data[key], dtype=jnp.int32)
                break
        else:
            data_indices = jnp.arange(assignments.shape[0], dtype=jnp.int32)

    # -1 (unassigned) is mapped to the n_classes bucket and then dropped.
    class_populations = jnp.bincount(
        jnp.where(assignments >= 0, assignments, n_classes),
        length=n_classes + 1,
    )[:n_classes]

    return Class2DCarry(
        class_averages=class_averages,
        data_indices=data_indices,
        assignments=assignments,
        angles=angles,
        shifts=shifts,
        class_populations=class_populations,
    )


def restart_carry_for_subset(
    class_averages: Class2DAverage,
    subset_indices: Int[Array, " subset_size"],
    n_classes: int,
) -> Class2DCarry:
    """Carry for restarting a minibatch run: keep the learned ``class_averages``
    but reset the per-image state to "unassigned" for a fresh subset.

    Only the class averages carry information across minibatch iterations; the
    first ``b-lloyd`` assignment of each new subset rebuilds the per-image state
    from them, so it is reset to ``-1`` here. ``subset_indices`` are the dataset
    indices of the new subset, in the order they appear in the extracted data.
    """
    subset_indices = jnp.asarray(subset_indices, dtype=jnp.int32)
    subset_size = subset_indices.shape[0]
    return Class2DCarry(
        class_averages=class_averages,
        data_indices=subset_indices,
        assignments=jnp.full((subset_size,), -1, dtype=jnp.int32),
        angles=jnp.zeros((subset_size,), dtype=float),
        shifts=jnp.zeros((subset_size, 2), dtype=float),
        class_populations=jnp.zeros((n_classes,), dtype=jnp.int32),
    )


def carry_over_subset_state(
    carry: Class2DCarry,
    old_subset_indices: Int[Array, " old_size"],
    new_subset_indices: Int[Array, " new_size"],
    n_images: int,
    n_classes: int,
) -> Class2DCarry:
    """Re-index per-image state from a previous minibatch onto a new one.

    A fresh minibatch starts fully unassigned (``-1``). Any image that also
    appeared in the previous minibatch already contributed to the running class
    averages with a particular assignment and pose, so we restore that state for
    it — otherwise Hartigan's leave-one-out would treat it as a brand-new sample
    and double-count it. Images not in the previous minibatch stay unassigned
    with an identity pose.

    ``carry``'s ``assignments``/``angles``/``shifts`` are indexed by position in
    the OLD subset; the returned carry has them re-indexed to the NEW subset.
    ``class_averages`` is passed through unchanged and ``class_populations`` is
    recomputed from the restored assignments (``-1`` counts toward nothing).
    """
    old_size = old_subset_indices.shape[0]

    # position of each global image index within the old subset (-1 if absent)
    old_pos_of_global = jnp.full((n_images,), -1, dtype=jnp.int32)
    old_pos_of_global = old_pos_of_global.at[old_subset_indices].set(
        jnp.arange(old_size, dtype=jnp.int32)
    )
    old_pos = old_pos_of_global[new_subset_indices]  # -1 where the image is new
    was_in_old = old_pos >= 0
    safe_pos = jnp.where(was_in_old, old_pos, 0)  # avoid OOB gather at -1

    assignments = jnp.where(was_in_old, carry["assignments"][safe_pos], -1)
    angles = jnp.where(was_in_old, carry["angles"][safe_pos], 0.0)
    shifts = jnp.where(was_in_old[:, None], carry["shifts"][safe_pos], 0.0)

    class_idxs = jnp.arange(n_classes)
    class_populations = jnp.sum(assignments[None, :] == class_idxs[:, None], axis=1)

    return Class2DCarry(
        class_averages=carry["class_averages"],
        data_indices=jnp.asarray(new_subset_indices, dtype=jnp.int32),
        assignments=assignments,
        angles=angles,
        shifts=shifts,
        class_populations=class_populations,
    )
