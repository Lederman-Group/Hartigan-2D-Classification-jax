"""Tests for the full-resolution re-alignment used in post-processing.

`align_to_assigned_classes` refines a finished solution by searching a pose for
each image against *only* the centroid it is already assigned to. The search
itself is the same `LloydHierarchicalSE3Search` the assignment step uses, so what
these tests pin down is the part that is new: that each image is gathered against
the right class average, and that batching over images does not change the result.
"""

import jax.numpy as jnp
import jax.random as jr
import pytest
from cryojax.simulator import BasicImageConfig

from hartigan_2dclass._2dclass_util._assignments.lloyd import (
    _compute_distance_batch_class,
)
from hartigan_2dclass._2dclass_util._grid_search import LloydHierarchicalSE3Search
from hartigan_2dclass._2dclass_util._postprocessing import (
    _align_batch_to_assigned_classes,
    _count_class_populations,
)
from hartigan_2dclass.core import Class2DAverage
from hartigan_2dclass.operators import FourierMask, RotateFFT


BOX = 48
N_IMAGES = 12
N_CLASSES = 3
ROTATION_OPTIONS = dict(order=0, mode="constant", cval=0.0)


@pytest.fixture
def image_config() -> BasicImageConfig:
    return BasicImageConfig(
        shape=(BOX, BOX),
        pixel_size=1.0,
        voltage_in_kilovolts=300.0,
        precompute_mode="all",
    )


@pytest.fixture
def mask() -> FourierMask:
    return FourierMask(jnp.ones((BOX, BOX)))


@pytest.fixture
def grid_search() -> LloydHierarchicalSE3Search:
    return LloydHierarchicalSE3Search(
        shift_search_range_in_A=3.0, base_res=1, n_candidates=4, n_rounds=3
    )


def _blob_template(key) -> jnp.ndarray:
    """A smooth, rotationally asymmetric real-space image."""
    k_pos, k_amp = jr.split(key)
    grid = jnp.arange(BOX) - BOX / 2
    yy, xx = jnp.meshgrid(grid, grid, indexing="ij")

    centers = jr.uniform(k_pos, (4, 2), minval=-BOX / 5, maxval=BOX / 5)
    amps = jr.uniform(k_amp, (4,), minval=0.5, maxval=1.5)

    image = jnp.zeros((BOX, BOX))
    for (cy, cx), amp in zip(centers, amps):
        image += amp * jnp.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 3.0**2))
    return image


def _class_averages_from_templates(templates) -> Class2DAverage:
    """Wrap templates as a `Class2DAverage` whose `rhs / lhs` is the template."""
    return Class2DAverage(
        lhs=jnp.ones((templates.shape[0], BOX, BOX // 2 + 1), dtype=complex),
        rhs=jnp.fft.rfftn(templates, axes=(-2, -1)).astype(complex),
    )


def test_matches_the_full_search_at_the_assigned_class(image_config, mask, grid_search):
    """Aligning to one centroid reproduces the all-classes search at that centroid.

    The assignment step scores every image against every class; post-processing
    scores it against one. For an image assigned to class `c`, the two must return
    the same pose -- otherwise the refinement is aligning to the wrong average.
    """
    k_im, k_ctf, k_tmpl, k_as = jr.split(jr.key(0), 4)
    images_fft = (
        jr.normal(k_im, (N_IMAGES, BOX, BOX // 2 + 1))
        + 1j * jr.normal(k_im, (N_IMAGES, BOX, BOX // 2 + 1))
    ).astype(complex)
    ctfs = 0.5 + jr.uniform(k_ctf, (N_IMAGES, BOX, BOX // 2 + 1))
    templates = jnp.stack(
        [_blob_template(k) for k in jr.split(k_tmpl, N_CLASSES)], axis=0
    )
    class_averages = _class_averages_from_templates(templates)
    assignments = jr.randint(k_as, (N_IMAGES,), 0, N_CLASSES)

    _, angles, shifts = _align_batch_to_assigned_classes(
        images_fft,
        ctfs,
        assignments,
        class_averages,
        image_config,
        mask,
        grid_search,
        ROTATION_OPTIONS,
        n_images_in_parallel=5,  # deliberately not a divisor of N_IMAGES
        n_angles_in_parallel=2,
    )

    _, all_angles, all_shifts = _compute_distance_batch_class(
        images_fft,
        ctfs,
        class_averages,
        image_config,
        mask,
        grid_search,
        ROTATION_OPTIONS,
        1,
        2,
    )
    rows = jnp.arange(N_IMAGES)
    assert jnp.allclose(angles, all_angles[rows, assignments])
    assert jnp.allclose(shifts, all_shifts[rows, assignments])


def test_recovers_a_known_rotation(image_config, mask, grid_search):
    """A noiseless rotated copy of its centroid is aligned back to the true angle."""
    k_tmpl, k_ang, k_as = jr.split(jr.key(1), 3)
    templates = jnp.stack(
        [_blob_template(k) for k in jr.split(k_tmpl, N_CLASSES)], axis=0
    )
    class_averages = _class_averages_from_templates(templates)
    assignments = jr.randint(k_as, (N_IMAGES,), 0, N_CLASSES)
    true_angles = jr.uniform(k_ang, (N_IMAGES,), minval=0.0, maxval=360.0)

    # Build each image the way the loss expects to find it: the assigned class
    # average, rotated, with a flat CTF and no shift.
    frequency_grid = image_config.get_frequency_grid(
        physical=False, full=False, padding=False
    )
    images_fft = jnp.stack(
        [
            RotateFFT(true_angles[i], frequency_grid, complex, **ROTATION_OPTIONS).mv(
                class_averages.rhs[assignments[i]]
            )
            for i in range(N_IMAGES)
        ],
        axis=0,
    )
    ctfs = jnp.ones((N_IMAGES, BOX, BOX // 2 + 1))

    _, angles, _ = _align_batch_to_assigned_classes(
        images_fft,
        ctfs,
        assignments,
        class_averages,
        image_config,
        mask,
        grid_search,
        ROTATION_OPTIONS,
        n_images_in_parallel=4,
        n_angles_in_parallel=4,
    )

    # The finest grid here is 6 * 2**(base_res + n_rounds) = 384 angles, i.e. a
    # spacing just under 1 degree.
    error = jnp.abs((angles - true_angles + 180.0) % 360.0 - 180.0)
    assert float(error.max()) < 2.0


def test_unassigned_images_do_not_wrap_to_the_last_class(image_config, mask, grid_search):
    """A -1 assignment is clamped, not silently read as class `n_classes - 1`."""
    k_im, k_tmpl = jr.split(jr.key(2))
    images_fft = (
        jr.normal(k_im, (2, BOX, BOX // 2 + 1))
        + 1j * jr.normal(k_im, (2, BOX, BOX // 2 + 1))
    ).astype(complex)
    ctfs = jnp.ones((2, BOX, BOX // 2 + 1))
    templates = jnp.stack(
        [_blob_template(k) for k in jr.split(k_tmpl, N_CLASSES)], axis=0
    )
    class_averages = _class_averages_from_templates(templates)

    _, unassigned_angles, _ = _align_batch_to_assigned_classes(
        images_fft,
        ctfs,
        jnp.array([-1, -1]),
        class_averages,
        image_config,
        mask,
        grid_search,
        ROTATION_OPTIONS,
        n_images_in_parallel=2,
        n_angles_in_parallel=2,
    )
    _, class0_angles, _ = _align_batch_to_assigned_classes(
        images_fft,
        ctfs,
        jnp.array([0, 0]),
        class_averages,
        image_config,
        mask,
        grid_search,
        ROTATION_OPTIONS,
        n_images_in_parallel=2,
        n_angles_in_parallel=2,
    )
    assert jnp.allclose(unassigned_angles, class0_angles)


def test_class_populations_ignore_unassigned():
    assignments = jnp.array([0, 2, -1, 2, 1, -1])
    populations = _count_class_populations(assignments, N_CLASSES)
    assert populations.shape == (N_CLASSES,)
    assert jnp.array_equal(populations, jnp.array([1, 1, 2]))
