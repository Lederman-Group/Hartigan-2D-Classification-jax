import pathlib

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Int

from hartigan_2dclass.core import Class2DAverage, Class2DCarry, Class2DData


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

    The restored averages are only valid at the box size the run was fitted at.
    To score or re-average a finished run at a *different* resolution, use
    ``hartigan_2dclass.utils.init_carry_from_solution``, which reads the same
    file but zeroes the averages so they can be rebuilt for new data.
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
    *,
    class_populations: Int[Array, " n_classes"] | None = None,
) -> Class2DCarry:
    """Carry for a fresh minibatch subset: keep the learned ``class_averages``
    but reset the per-image state to "unassigned".

    A new subset's rows refer to different particles, so the incoming
    ``assignments``/``angles``/``shifts`` mean nothing for it and are reset to
    ``-1`` and the identity pose. ``subset_indices`` are the dataset indices of
    the new subset, in the order they appear in the extracted data. The caller is
    responsible for producing per-image state again -- either a batched
    assignment, or (for the batch-Hartigan minibatch loop) by letting the
    unassigned rows be placed from scratch.

    ``class_populations`` defaults to zeros, which is right only when the caller
    rebuilds them before they are read. Pass the previous subset's populations
    when the next assignment needs them: `b-hartigan` scores any class whose
    population is zero as ``+inf`` so that an empty class is never selected, and
    with *every* population zero every score is ``+inf`` and ``argmin`` silently
    returns class 0 for every image. The populations describe the same subset the
    ``class_averages`` do, so the two belong together.
    """
    subset_indices = jnp.asarray(subset_indices, dtype=jnp.int32)
    subset_size = subset_indices.shape[0]
    if class_populations is None:
        class_populations = jnp.zeros((n_classes,), dtype=jnp.int32)
    return Class2DCarry(
        class_averages=class_averages,
        data_indices=subset_indices,
        assignments=jnp.full((subset_size,), -1, dtype=jnp.int32),
        angles=jnp.zeros((subset_size,), dtype=float),
        shifts=jnp.zeros((subset_size, 2), dtype=float),
        class_populations=class_populations,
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


# --------------------------------------------------------------------------- #
# Minibatch pool bookkeeping.
#
# The online Hartigan minibatch loop keeps a pool of two batches: the batch it
# processed last iteration (assigned, and backing the current class averages) and
# a freshly drawn batch appended to it as unassigned rows. The sweep walks only
# the new rows, so a new sample is asked the Hartigan question -- given everything
# already clustered, where does this one belong? -- against a real pool.
# --------------------------------------------------------------------------- #


def _populations_from_assignments(
    assignments: Int[Array, " n_images"], n_classes: int
) -> Int[Array, " n_classes"]:
    """Count members per class. A ``-1`` (unassigned) row counts toward nothing.

    Note ``jnp.bincount`` cannot be used directly here: it would fold ``-1`` into
    a real class.
    """
    class_idxs = jnp.arange(n_classes)
    return jnp.sum(assignments[None, :] == class_idxs[:, None], axis=1)


def concat_class2d_data(first: Class2DData, second: Class2DData) -> Class2DData:
    """Stack two batches of raw data into one pool, ``first`` rows then ``second``.

    ``image_config`` and ``mask`` are taken from ``first``; both batches must have
    been extracted at the same box size for that to be meaningful.
    """
    if first["is_precomputed"] or second["is_precomputed"]:
        raise ValueError(
            "`concat_class2d_data` expects raw data. Precomputed contributions are "
            "tied to a carry's poses, so they are rebuilt per sweep rather than "
            "concatenated."
        )
    if first["images_fft"].shape[1:] != second["images_fft"].shape[1:]:
        raise ValueError(
            f"Image shapes differ: {first['images_fft'].shape[1:]} vs "
            f"{second['images_fft'].shape[1:]}. Both batches must use the same box size."
        )
    return Class2DData(
        images_fft=jnp.concatenate([first["images_fft"], second["images_fft"]], axis=0),
        ctfs=jnp.concatenate([first["ctfs"], second["ctfs"]], axis=0),
        image_config=first["image_config"],
        mask=first["mask"],
        is_precomputed=False,
    )


def append_unassigned_images(
    carry: Class2DCarry,
    new_indices: Int[Array, " n_new"],
    n_classes: int,
) -> Class2DCarry:
    """Append ``new_indices`` to ``carry`` as unassigned rows.

    The new rows get assignment ``-1`` and an identity pose: they are genuinely new
    samples, with no contribution to the class averages yet. The Hartigan sweep
    skips the leave-one-out removal for them and the grid search finds their pose
    from scratch. ``class_averages`` is passed through unchanged and
    ``class_populations`` is recomputed (so the new rows add nothing).
    """
    new_indices = jnp.asarray(new_indices, dtype=jnp.int32)
    n_new = new_indices.shape[0]
    assignments = jnp.concatenate(
        [carry["assignments"], jnp.full((n_new,), -1, dtype=carry["assignments"].dtype)]
    )
    return Class2DCarry(
        class_averages=carry["class_averages"],
        data_indices=jnp.concatenate([carry["data_indices"], new_indices]),
        assignments=assignments,
        angles=jnp.concatenate(
            [carry["angles"], jnp.zeros((n_new,), dtype=carry["angles"].dtype)]
        ),
        shifts=jnp.concatenate(
            [carry["shifts"], jnp.zeros((n_new, 2), dtype=carry["shifts"].dtype)]
        ),
        class_populations=_populations_from_assignments(assignments, n_classes),
    )


def take_class2d_data(data: Class2DData, start: int, stop: int) -> Class2DData:
    """Keep rows ``[start, stop)`` of a pool of raw data."""
    return Class2DData(
        images_fft=data["images_fft"][start:stop],
        ctfs=data["ctfs"][start:stop],
        image_config=data["image_config"],
        mask=data["mask"],
        is_precomputed=data["is_precomputed"],
    )


def take_carry_images(
    carry: Class2DCarry, start: int, stop: int, n_classes: int
) -> Class2DCarry:
    """Keep the per-image rows ``[start, stop)`` of a pool carry.

    ``class_averages`` is passed through as-is: it is a pool-level quantity, and
    the caller re-accumulates it over the retained rows before the next sweep.
    ``class_populations`` is recomputed so it describes the retained rows only.
    """
    assignments = carry["assignments"][start:stop]
    return Class2DCarry(
        class_averages=carry["class_averages"],
        data_indices=carry["data_indices"][start:stop],
        assignments=assignments,
        angles=carry["angles"][start:stop],
        shifts=carry["shifts"][start:stop],
        class_populations=_populations_from_assignments(assignments, n_classes),
    )
