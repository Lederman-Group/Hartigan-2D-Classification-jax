"""Tests for building a ``Class2DCarry`` from a result that already exists.

These functions exist so a finished classification -- one of this package's own
runs, a cryoSPARC job, or a ground-truth labelling -- can be re-averaged and
scored against data extracted at a box size other than the one it was fitted at.
Two things have to hold for that to work, and both are pinned here:

* the zeroed ``class_averages`` placeholder must be shaped for the *data*, i.e.
  Fourier-shaped ``(n_classes, y, x // 2 + 1)``, not real-space ``(y, x)``; and
* the pose conventions of the foreign result must be converted on the way in --
  cryoSPARC shifts are in pixels with the opposite sign, and both cryoSPARC and
  RELION measure the in-plane angle the other way round.

Everything is synthesised in-process; no fixture files and no GPU.
"""

import cryojax.ndimage as cxim
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from cryojax.simulator import BasicImageConfig

from hartigan_2dclass.core import Class2DData
from hartigan_2dclass.operators import FourierMask
from hartigan_2dclass.utils import (
    csparc_array_to_dataframe,
    empty_class_averages,
    init_carry_from_csparc_results,
    init_carry_from_solution,
    init_carry_from_true_labels,
)


BOX = 16
N_IMAGES = 8
N_CLASSES = 3
PIXEL_SIZE = 1.5


def _make_data(shape=(BOX, BOX), n_images=N_IMAGES, pixel_size=PIXEL_SIZE) -> Class2DData:
    image_config = BasicImageConfig(
        shape=shape,
        pixel_size=pixel_size,
        voltage_in_kilovolts=300.0,
        precompute_mode="all",
    )
    fourier_shape = (n_images, shape[0], shape[1] // 2 + 1)
    coordinate_grid = image_config.get_coordinate_grid(physical=True)
    return Class2DData(
        images_fft=jnp.zeros(fourier_shape, dtype=jnp.complex64),
        ctfs=jnp.ones(fourier_shape, dtype=jnp.float32),
        image_config=image_config,
        mask=FourierMask(
            cxim.CircularCosineMask(
                coordinate_grid, radius=shape[0] / 2, rolloff_width=1.0
            ).get()
        ),
        is_precomputed=False,
    )


def _write_solution(tmp_path, assignments, extra=None):
    """A stand-in for the ``final_solution.npz`` a fit writes."""
    n = len(assignments)
    path = tmp_path / "final_solution.npz"
    np.savez(
        path,
        assignments=np.asarray(assignments, dtype=np.int32),
        angles=np.linspace(-170.0, 170.0, n).astype(np.float32),
        shifts=np.arange(2 * n, dtype=np.float32).reshape(n, 2),
        class_averages_lhs=np.zeros((N_CLASSES, BOX, BOX // 2 + 1), np.complex64),
        class_averages_rhs=np.zeros((N_CLASSES, BOX, BOX // 2 + 1), np.complex64),
        **(extra or {}),
    )
    return path


def _make_csparc_array(classes, shifts_in_pixels, poses_in_radians):
    """A stand-in for a ``J<n>_<iter>_particles.cs`` structured array.

    Field names, shapes and dtypes match a real cryoSPARC 2D classification file:
    class is ``(n,) uint32``, shift is ``(n, 2) float32``, pose is ``(n,) float32``.
    """
    n = len(classes)
    dtype = np.dtype(
        [
            ("uid", "<u8"),
            ("blob/path", "S16"),
            ("alignments2D/class", "<u4"),
            ("alignments2D/shift", "<f4", (2,)),
            ("alignments2D/pose", "<f4"),
        ]
    )
    array = np.zeros(n, dtype=dtype)
    array["uid"] = np.arange(n)
    array["blob/path"] = [b"particles.mrc"] * n
    array["alignments2D/class"] = np.asarray(classes, dtype=np.uint32)
    array["alignments2D/shift"] = np.asarray(shifts_in_pixels, dtype=np.float32)
    array["alignments2D/pose"] = np.asarray(poses_in_radians, dtype=np.float32)
    return array


# --------------------------------------------------------------------------- #
# empty_class_averages
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("shape", [(BOX, BOX), (BOX, BOX * 2), (10, 6)])
def test_empty_averages_are_fourier_shaped(shape):
    """The placeholder must match the data's Fourier shape, not its real-space one.

    ``Class2DAveraging`` accumulates per class over ``data["images_fft"]``, whose
    last axis is halved by the real FFT. Sizing the placeholder from
    ``image_config.shape`` instead would give an average that cannot hold what
    the averaging step produces.
    """
    data = _make_data(shape=shape)
    averages = empty_class_averages(N_CLASSES, data)

    expected = (N_CLASSES, shape[0], shape[1] // 2 + 1)
    assert averages.lhs.shape == expected
    assert averages.rhs.shape == expected
    assert averages.lhs.shape[1:] == data["images_fft"].shape[1:]
    assert averages.lhs.shape[1:] != data["image_config"].shape
    assert not jnp.any(averages.lhs) and not jnp.any(averages.rhs)


# --------------------------------------------------------------------------- #
# init_carry_from_solution
# --------------------------------------------------------------------------- #
def test_solution_round_trips_per_image_state(tmp_path):
    assignments = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    path = _write_solution(tmp_path, assignments)
    data = _make_data()

    carry = init_carry_from_solution(path, data, N_CLASSES)

    with np.load(path) as saved:
        assert np.array_equal(np.asarray(carry["assignments"]), saved["assignments"])
        assert np.array_equal(np.asarray(carry["angles"]), saved["angles"])
        assert np.array_equal(np.asarray(carry["shifts"]), saved["shifts"])
    assert np.array_equal(
        np.asarray(carry["class_populations"]), np.bincount(assignments, minlength=3)
    )
    # The stored averages are deliberately discarded, not restored.
    assert carry["class_averages"].rhs.shape == (N_CLASSES, BOX, BOX // 2 + 1)
    assert not jnp.any(carry["class_averages"].rhs)


def test_solution_populations_ignore_unassigned(tmp_path):
    """A ``-1`` assignment counts toward no class rather than wrapping to the last."""
    assignments = np.array([-1, -1, 0, 0, 1, 1, 1, 2])
    carry = init_carry_from_solution(
        _write_solution(tmp_path, assignments), _make_data(), N_CLASSES
    )
    assert np.array_equal(np.asarray(carry["class_populations"]), [2, 3, 1])


@pytest.mark.parametrize("key", ["data_indices", "subset_indices"])
def test_solution_prefers_stored_indices(tmp_path, key):
    """A subset checkpoint must not be silently re-paired with ``arange``."""
    stored = np.arange(100, 100 + N_IMAGES, dtype=np.int32)
    path = _write_solution(tmp_path, np.zeros(N_IMAGES, int), extra={key: stored})

    carry = init_carry_from_solution(path, _make_data(), N_CLASSES)
    assert np.array_equal(np.asarray(carry["data_indices"]), stored)


def test_solution_falls_back_to_arange(tmp_path):
    path = _write_solution(tmp_path, np.zeros(N_IMAGES, int))
    carry = init_carry_from_solution(path, _make_data(), N_CLASSES)
    assert np.array_equal(np.asarray(carry["data_indices"]), np.arange(N_IMAGES))


def test_solution_rejects_mismatched_image_count(tmp_path):
    """The carry must line up with the data it will be scored against."""
    path = _write_solution(tmp_path, np.zeros(N_IMAGES, int))
    with pytest.raises(ValueError, match="assignments"):
        init_carry_from_solution(path, _make_data(n_images=N_IMAGES + 1), N_CLASSES)


def test_solution_rejects_mismatched_data_indices(tmp_path):
    path = _write_solution(tmp_path, np.zeros(N_IMAGES, int))
    with pytest.raises(ValueError, match="data_indices"):
        init_carry_from_solution(
            path, _make_data(), N_CLASSES, data_indices=jnp.arange(N_IMAGES - 1)
        )


# --------------------------------------------------------------------------- #
# init_carry_from_csparc_results
# --------------------------------------------------------------------------- #
def test_csparc_shifts_are_negated_and_scaled_to_angstroms(tmp_path):
    shifts_in_pixels = np.arange(2 * N_IMAGES, dtype=np.float32).reshape(N_IMAGES, 2)
    path = tmp_path / "particles.cs.npy"
    np.save(
        path,
        _make_csparc_array(np.zeros(N_IMAGES, int), shifts_in_pixels, np.zeros(N_IMAGES)),
        allow_pickle=False,
    )

    carry = init_carry_from_csparc_results(path, _make_data(), N_CLASSES)
    np.testing.assert_allclose(
        np.asarray(carry["shifts"]), -shifts_in_pixels * PIXEL_SIZE, rtol=1e-6
    )


@pytest.mark.parametrize(
    ("pose_in_degrees", "expected"),
    [
        (0.0, -180.0),  # 180 - 0 = 180, which wraps to the -180 end
        (90.0, 90.0),
        (180.0, 0.0),
        (270.0, -90.0),  # 180 - 270 = -90
        (-90.0, -90.0),  # 180 + 90 = 270 -> wraps to -90
    ],
)
def test_csparc_angles_are_reflected_and_wrapped(tmp_path, pose_in_degrees, expected):
    """cryoSPARC measures the in-plane angle the other way round, in radians."""
    poses = np.full(N_IMAGES, np.deg2rad(pose_in_degrees))
    path = tmp_path / "particles.cs.npy"
    np.save(
        path,
        _make_csparc_array(np.zeros(N_IMAGES, int), np.zeros((N_IMAGES, 2)), poses),
        allow_pickle=False,
    )

    carry = init_carry_from_csparc_results(path, _make_data(), N_CLASSES)
    np.testing.assert_allclose(
        np.asarray(carry["angles"]), np.full(N_IMAGES, expected), atol=1e-4
    )
    # Half-open: 180 degrees wraps to -180, the same rotation.
    assert np.all(np.asarray(carry["angles"]) >= -180.0)
    assert np.all(np.asarray(carry["angles"]) < 180.0)


def test_csparc_classes_become_signed(tmp_path):
    """The file stores classes unsigned; a signed dtype is what the ``-1``
    unassigned convention downstream needs."""
    classes = np.array([0, 1, 2, 2, 1, 0, 0, 2])
    path = tmp_path / "particles.cs.npy"
    np.save(
        path,
        _make_csparc_array(classes, np.zeros((N_IMAGES, 2)), np.zeros(N_IMAGES)),
        allow_pickle=False,
    )

    carry = init_carry_from_csparc_results(path, _make_data(), N_CLASSES)
    assert jnp.issubdtype(carry["assignments"].dtype, jnp.signedinteger)
    assert np.array_equal(np.asarray(carry["assignments"]), classes)
    assert np.array_equal(
        np.asarray(carry["class_populations"]), np.bincount(classes, minlength=3)
    )


def test_csparc_array_to_dataframe_decodes_and_keeps_vector_fields():
    array = _make_csparc_array(
        [0, 1], np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([0.0, 1.0])
    )
    frame = csparc_array_to_dataframe(array)

    assert list(frame.columns) == list(array.dtype.names)
    assert frame["blob/path"].tolist() == ["particles.mrc"] * 2
    np.testing.assert_allclose(np.stack(frame["alignments2D/shift"]), [[1, 2], [3, 4]])


def test_csparc_array_to_dataframe_rejects_unstructured_input():
    with pytest.raises(OSError, match="structured array"):
        csparc_array_to_dataframe(np.zeros((4, 2)))


# --------------------------------------------------------------------------- #
# init_carry_from_true_labels
# --------------------------------------------------------------------------- #
class _FakeParameterFile:
    """Just the ``particle_data`` frame ``init_carry_from_true_labels`` reads."""

    def __init__(self, particle_data):
        self.particle_data = particle_data


class _FakeRelionDataset:
    def __init__(self, particle_data):
        self.parameter_file = _FakeParameterFile(particle_data)


def test_true_labels_take_poses_from_the_starfile():
    psi = np.linspace(-170.0, 170.0, N_IMAGES)
    origin_x = np.arange(N_IMAGES, dtype=float)
    origin_y = -np.arange(N_IMAGES, dtype=float)
    dataset = _FakeRelionDataset(
        pd.DataFrame(
            {
                "rlnAnglePsi": psi,
                "rlnOriginXAngst": origin_x,
                "rlnOriginYAngst": origin_y,
            }
        )
    )
    labels = np.array([0, 1, 2, 0, 1, 2, 0, 1])

    carry = init_carry_from_true_labels(dataset, labels, _make_data(), N_CLASSES)

    expected_angles = ((-psi + 180 + 180) % 360) - 180
    np.testing.assert_allclose(np.asarray(carry["angles"]), expected_angles, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(carry["shifts"]), np.stack([-origin_x, -origin_y], axis=1), atol=1e-4
    )
    assert np.array_equal(np.asarray(carry["assignments"]), labels)
    assert np.array_equal(
        np.asarray(carry["class_populations"]), np.bincount(labels, minlength=3)
    )
