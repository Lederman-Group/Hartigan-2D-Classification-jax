"""Tests for the incremental class-average update used by online Hartigan.

The online Hartigan assignment maintains the class averages incrementally: when a
sample is reassigned it is *removed* from its old cluster and *added* to its new
one via ``_add_or_remove_sample_from_class_average``, instead of recomputing every
average from scratch. For the algorithm to be correct this incremental update must
reproduce a full from-scratch recompute exactly (up to floating-point error).

These tests pin down that equivalence, and the closely related invariant that the
centering step (``centers_rhs=True``) leaves the ``rhs`` decomposable as a plain
sum of per-sample contributions — the property the incremental removal relies on.

Everything runs in the default dtype (float32), matching the pipeline, so the
tolerances below reflect what the real algorithm actually sees.
"""

import cryojax.ndimage as cxim
import jax.numpy as jnp
import jax.random as jr
import pytest
from cryojax.simulator import BasicImageConfig

from hartigan_2dclass._2dclass_util._assignments.hartigan import (
    _add_or_remove_sample_from_class_average,
    _compute_online_hartigan_assignments,
)
from hartigan_2dclass._2dclass_util._averaging_tool import (
    _accumulate_per_class,
    _adj_rotate_and_translate_image_batch,
    _adj_rotate_image_batch,
    Class2DAveraging,
)
from hartigan_2dclass._2dclass_util._grid_search import (
    HartiganHierarchicalSE3Search,
)
from hartigan_2dclass.core import Class2DAverage, Class2DCarry, Class2DData
from hartigan_2dclass.operators import FourierMask


BOX = 64
N_IMAGES = 40
N_CLASSES = 3
ROTATION_OPTIONS = dict(order=0, mode="constant", cval=0.0)

# Relative error tolerated between incremental and from-scratch results. In
# float32 a sum of ~N terms carries ~1e-6 relative error, so this is generous;
# a failure here means a genuine inconsistency, not rounding.
REL_TOL = 1e-4


@pytest.fixture
def image_config() -> BasicImageConfig:
    # precompute_mode="all" matches the pipeline (DatasetPreprocessor) and stores
    # the frequency grids as concrete arrays, avoiding tracer issues when
    # get_frequency_grid is called inside a traced fori_loop.
    return BasicImageConfig(
        shape=(BOX, BOX),
        pixel_size=1.0,
        voltage_in_kilovolts=300.0,
        precompute_mode="all",
    )


@pytest.fixture
def mask(image_config) -> cxim.AbstractMask:
    coordinate_grid = image_config.get_coordinate_grid(physical=True)
    return cxim.Rectangular2DCosineMask(
        coordinate_grid, x_width=BOX * 1.0, y_width=BOX * 1.0, rolloff_width=0.1
    )


def _random_problem(key, shift_scale):
    """Random Fourier-space images, CTFs, poses and cluster assignments."""
    k_im, k_ph, k_ctf, k_ang, k_sh, k_as = jr.split(key, 6)
    images = (
        jr.normal(k_im, (N_IMAGES, BOX, BOX // 2 + 1))
        + 1j * jr.normal(k_ph, (N_IMAGES, BOX, BOX // 2 + 1))
    ).astype(jnp.complex64)
    ctfs = (0.5 + jr.uniform(k_ctf, (N_IMAGES, BOX, BOX // 2 + 1))).astype(jnp.float32)
    angles = jr.uniform(k_ang, (N_IMAGES,), minval=0.0, maxval=360.0)
    shifts = jr.uniform(k_sh, (N_IMAGES, 2), minval=-shift_scale, maxval=shift_scale)
    assignments = jr.randint(k_as, (N_IMAGES,), 0, N_CLASSES)
    return images, ctfs, angles, shifts, assignments


def _scratch_average(images, ctfs, angles, shifts, assignments, image_config):
    """
    Class averages built from scratch, the reference the incremental path must match.
    """
    adj_images = _adj_rotate_and_translate_image_batch(
        ctfs * images,
        angles,
        shifts,
        image_config,
        n_images_in_parallel=N_IMAGES,
        rotation_options=ROTATION_OPTIONS,
    )
    adj_ctfs2 = _adj_rotate_image_batch(
        jnp.abs(ctfs) ** 2,
        angles,
        image_config,
        n_images_in_parallel=N_IMAGES,
        rotation_options=ROTATION_OPTIONS,
    )
    rhs = _accumulate_per_class(adj_images, assignments, N_CLASSES)
    lhs = _accumulate_per_class(adj_ctfs2, assignments, N_CLASSES)
    return Class2DAverage(lhs=lhs, rhs=rhs)


def _rel_err(actual, reference):
    return float(jnp.abs(actual - reference).max() / (jnp.abs(reference).max() + 1e-12))


def _empty_average():
    return Class2DAverage(
        lhs=jnp.zeros((N_CLASSES, BOX, BOX // 2 + 1), jnp.complex64),
        rhs=jnp.zeros((N_CLASSES, BOX, BOX // 2 + 1), jnp.complex64),
    )


@pytest.mark.parametrize("shift_scale", [0.0, 3.0, 15.0])
def test_incremental_add_matches_scratch(image_config, shift_scale):
    """Adding samples one at a time reproduces the from-scratch class averages."""
    images, ctfs, angles, shifts, assignments = _random_problem(jr.key(0), shift_scale)
    scratch = _scratch_average(images, ctfs, angles, shifts, assignments, image_config)

    avg = _empty_average()
    for i in range(N_IMAGES):
        avg = _add_or_remove_sample_from_class_average(
            avg,
            assignments[i],
            jnp.asarray(1.0),
            images[i],
            ctfs[i],
            angles[i],
            shifts[i],
            image_config,
            ROTATION_OPTIONS,
        )

    assert _rel_err(avg.rhs, scratch.rhs) < REL_TOL
    assert _rel_err(avg.lhs, scratch.lhs) < REL_TOL


@pytest.mark.parametrize("shift_scale", [3.0, 15.0])
def test_incremental_move_matches_scratch(image_config, shift_scale):
    """A full sweep of remove(old pose) + add(new pose) matches a from-scratch recompute.

    This mirrors one online-Hartigan sweep: every sample is taken out of its old
    cluster at the pose it was stored with, then put into a (possibly different)
    cluster at a new pose. The running averages must end up identical to rebuilding
    them from scratch at the final assignments and poses.
    """
    images, ctfs, angles, old_shifts, old_assign = _random_problem(jr.key(1), shift_scale)
    k_ang, k_sh, k_as = jr.split(jr.key(2), 3)
    new_angles = jr.uniform(k_ang, (N_IMAGES,), minval=0.0, maxval=360.0)
    new_shifts = jr.uniform(k_sh, (N_IMAGES, 2), minval=-shift_scale, maxval=shift_scale)
    new_assign = jr.randint(k_as, (N_IMAGES,), 0, N_CLASSES)

    avg = _scratch_average(images, ctfs, angles, old_shifts, old_assign, image_config)
    for i in range(N_IMAGES):
        avg = _add_or_remove_sample_from_class_average(
            avg,
            old_assign[i],
            jnp.asarray(-1.0),
            images[i],
            ctfs[i],
            angles[i],
            old_shifts[i],
            image_config,
            ROTATION_OPTIONS,
        )
        avg = _add_or_remove_sample_from_class_average(
            avg,
            new_assign[i],
            jnp.asarray(1.0),
            images[i],
            ctfs[i],
            new_angles[i],
            new_shifts[i],
            image_config,
            ROTATION_OPTIONS,
        )

    scratch = _scratch_average(
        images, ctfs, new_angles, new_shifts, new_assign, image_config
    )
    assert _rel_err(avg.rhs, scratch.rhs) < REL_TOL
    assert _rel_err(avg.lhs, scratch.lhs) < REL_TOL


def test_uncentered_averaging_matches_scratch(image_config, mask):
    """Class2DAveraging with centers_rhs=False equals the plain from-scratch sum."""
    images, ctfs, angles, shifts, assignments = _random_problem(jr.key(3), 3.0)
    data = Class2DData(
        images_fft=images,
        ctfs=ctfs,
        image_config=image_config,
        mask=mask,
        is_precomputed=False,
    )
    carry = Class2DCarry(
        data_indices=jnp.arange(N_IMAGES),
        assignments=assignments,
        angles=angles,
        shifts=shifts,
        class_averages=_empty_average(),
        class_populations=jnp.bincount(assignments, length=N_CLASSES),
    )
    out = Class2DAveraging(n_classes=N_CLASSES)(
        data, carry, ROTATION_OPTIONS, centers_rhs=False, n_images_in_parallel=N_IMAGES
    )
    scratch = _scratch_average(images, ctfs, angles, shifts, assignments, image_config)
    assert _rel_err(out["class_averages"].rhs, scratch.rhs) < REL_TOL
    assert _rel_err(out["class_averages"].lhs, scratch.lhs) < REL_TOL


def test_centered_average_is_decomposable(image_config, mask):
    """After centers_rhs=True, rhs must equal a re-accumulation at the returned shifts.

    Centering folds each class' centre-of-mass into its members' shifts. If it
    instead phase-shifted the summed rhs, the result would no longer be a sum of
    per-sample contributions (rotation and translation don't commute), and the
    incremental removal in online Hartigan would not cancel — this guards that.
    """
    images, ctfs, angles, shifts, assignments = _random_problem(jr.key(4), 3.0)
    data = Class2DData(
        images_fft=images,
        ctfs=ctfs,
        image_config=image_config,
        mask=mask,
        is_precomputed=False,
    )
    carry = Class2DCarry(
        data_indices=jnp.arange(N_IMAGES),
        assignments=assignments,
        angles=angles,
        shifts=shifts,
        class_averages=_empty_average(),
        class_populations=jnp.bincount(assignments, length=N_CLASSES),
    )
    centered = Class2DAveraging(n_classes=N_CLASSES)(
        data, carry, ROTATION_OPTIONS, centers_rhs=True, n_images_in_parallel=N_IMAGES
    )
    # Rebuild from scratch at the *returned* (centered) shifts, no centering.
    recomputed = _scratch_average(
        images, ctfs, angles, centered["shifts"], assignments, image_config
    )
    assert _rel_err(centered["class_averages"].rhs, recomputed.rhs) < REL_TOL


def test_online_assignment_output_is_self_consistent(image_config, mask):
    """End-to-end: run one online-Hartigan sweep and check its output averages
    equal a from-scratch recompute at the assignments/poses it produced.

    This exercises the real ``_compute_online_hartigan_assignments`` (scoring +
    argmin + reseed + running-average maintenance). Whatever the sweep decides,
    the averages it hands back must be ``sum_i contribution(i, pose_i)`` for its
    own final assignments — otherwise later iterations score against stale/garbled
    templates.
    """
    coordinate_grid = image_config.get_coordinate_grid(physical=False)
    mask_array = cxim.CircularCosineMask(
        coordinate_grid, radius=BOX * 0.5, rolloff_width=1.0
    ).get()

    mask = FourierMask(array=mask_array)

    images, ctfs, angles, shifts, assignments = _random_problem(jr.key(7), 2.0)
    data = Class2DData(
        images_fft=images,
        ctfs=ctfs,
        image_config=image_config,
        mask=mask,
        is_precomputed=False,
    )
    carry = Class2DCarry(
        data_indices=jnp.arange(N_IMAGES),
        assignments=assignments,
        angles=angles,
        shifts=shifts,
        # start from a decomposable (from-scratch) average, as the pipeline does
        # after its pre-loop average(centers_rhs=True).
        class_averages=_scratch_average(
            images, ctfs, angles, shifts, assignments, image_config
        ),
        class_populations=jnp.bincount(assignments, length=N_CLASSES),
    )
    grid_search = HartiganHierarchicalSE3Search(
        shift_search_range_in_A=10.0, base_res=1, n_candidates=3, n_rounds=2
    )
    out = _compute_online_hartigan_assignments(
        class2d_data=data,
        class2d_carry=carry,
        n_classes=N_CLASSES,
        grid_search=grid_search,
        rotation_options=ROTATION_OPTIONS,
        n_classes_in_parallel=1,
        n_angles_in_parallel=1,
        averaging_tool=Class2DAveraging(n_classes=N_CLASSES),
    )
    reference = _scratch_average(
        images, ctfs, out["angles"], out["shifts"], out["assignments"], image_config
    )
    assert _rel_err(out["class_averages"].rhs, reference.rhs) < REL_TOL
    assert _rel_err(out["class_averages"].lhs, reference.lhs) < REL_TOL


def test_online_assignment_over_a_row_range_only_touches_those_rows(image_config):
    """The minibatch sweep: a pool of an assigned batch plus a new unassigned one,
    swept over the new rows only.

    Three things have to hold, and an off-by-one in ``image_range`` breaks at least
    one of them: the retained rows come back untouched, every new row gets placed,
    and the returned averages are still ``sum_i contribution(i, pose_i)`` over the
    whole pool.
    """
    coordinate_grid = image_config.get_coordinate_grid(physical=False)
    mask = FourierMask(
        array=cxim.CircularCosineMask(
            coordinate_grid, radius=BOX * 0.5, rolloff_width=1.0
        ).get()
    )

    # retained batch: assigned, with poses. new batch: unassigned, identity pose.
    ret_im, ret_ctf, ret_ang, ret_sh, ret_as = _random_problem(jr.key(11), 2.0)
    new_im, new_ctf, _, _, _ = _random_problem(jr.key(12), 2.0)

    images = jnp.concatenate([ret_im, new_im])
    ctfs = jnp.concatenate([ret_ctf, new_ctf])
    angles = jnp.concatenate([ret_ang, jnp.zeros(N_IMAGES)])
    shifts = jnp.concatenate([ret_sh, jnp.zeros((N_IMAGES, 2))])
    assignments = jnp.concatenate([ret_as, jnp.full((N_IMAGES,), -1, dtype=ret_as.dtype)])

    data = Class2DData(
        images_fft=images,
        ctfs=ctfs,
        image_config=image_config,
        mask=mask,
        is_precomputed=False,
    )
    # class averages back the retained rows only, as after the driver's
    # pre-sweep average over the pool.
    class_averages = _scratch_average(
        ret_im, ret_ctf, ret_ang, ret_sh, ret_as, image_config
    )
    carry = Class2DCarry(
        data_indices=jnp.arange(2 * N_IMAGES),
        assignments=assignments,
        angles=angles,
        shifts=shifts,
        class_averages=class_averages,
        class_populations=jnp.bincount(ret_as, length=N_CLASSES),
    )
    grid_search = HartiganHierarchicalSE3Search(
        shift_search_range_in_A=10.0, base_res=1, n_candidates=3, n_rounds=2
    )
    out = _compute_online_hartigan_assignments(
        class2d_data=data,
        class2d_carry=carry,
        n_classes=N_CLASSES,
        grid_search=grid_search,
        rotation_options=ROTATION_OPTIONS,
        n_classes_in_parallel=1,
        n_angles_in_parallel=1,
        averaging_tool=Class2DAveraging(n_classes=N_CLASSES),
        n_images_in_parallel=N_IMAGES,
        image_range=(N_IMAGES, 2 * N_IMAGES),
    )

    # the retained rows are untouched
    assert jnp.array_equal(out["assignments"][:N_IMAGES], ret_as)
    assert jnp.array_equal(out["angles"][:N_IMAGES], ret_ang)
    assert jnp.array_equal(out["shifts"][:N_IMAGES], ret_sh)

    # every new row was placed
    assert jnp.all(out["assignments"][N_IMAGES:] >= 0)

    # and the averages describe the whole pool at its final poses
    reference = _scratch_average(
        images, ctfs, out["angles"], out["shifts"], out["assignments"], image_config
    )
    assert _rel_err(out["class_averages"].rhs, reference.rhs) < REL_TOL
    assert _rel_err(out["class_averages"].lhs, reference.lhs) < REL_TOL
