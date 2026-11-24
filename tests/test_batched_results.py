"""Tests for streaming a dataset that does not fit in memory.

`build_carry_from_results` and `compute_kmeans_loss_in_batches` exist so a carry
can be built and scored for datasets of hundreds of thousands of particles, by
extracting one batch of images at a time instead of all of them. That is only
worth doing if it is *exact*, and it is exact only because both quantities are
plain sums over images: the class averages accumulate per class, and the k-means
loss sums per-image residuals against class averages that stay fixed.

So the property under test throughout is the same one: streaming over N batches
must reproduce what the all-at-once path produces, up to float32 summation
order. The tests run against a real (tiny) RELION dataset written to disk, so
the actual `extract_data` path is exercised rather than a stand-in.
"""

import pathlib

import cryojax.simulator as cxs
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from cryospax import (
    RelionParticleDataset,
    RelionParticleParameterFile,
    simulate_particle_stack,
)

from hartigan_2dclass import DatasetPreprocessor
from hartigan_2dclass._2dclass_util._averaging_tool import Class2DAveraging
from hartigan_2dclass._2dclass_util._loss import compute_kmeans_loss
from hartigan_2dclass._2dclass_util.toolbox import ROTATION_OPTIONS
from hartigan_2dclass.utils import (
    build_carry_from_results,
    compute_kmeans_loss_in_batches,
    init_carry_from_csparc_results,
    init_carry_from_solution,
    init_carry_from_true_labels,
)


BOX = 16
PIXEL_SIZE = 2.0
N_IMAGES = 12
N_CLASSES = 3
N_IN_PARALLEL = 4

# Relative error tolerated between the streamed and all-at-once results. The two
# sum the same terms in a different order in float32, which costs ~1e-7; a
# failure here means terms were dropped, double-counted or misaligned.
REL_TOL = 1e-4


@pytest.fixture(scope="module")
def dataset(tmp_path_factory) -> RelionParticleDataset:
    """A real 12-particle RELION dataset on disk, images being plain noise."""
    project = tmp_path_factory.mktemp("relion_project")
    path_to_starfile = project / "particles.star"

    parameter_file = RelionParticleParameterFile(
        path_to_starfile, mode="w", exist_ok=True
    )
    parameter_file.append(
        {
            "image_config": cxs.BasicImageConfig(
                shape=(BOX, BOX),
                pixel_size=PIXEL_SIZE,
                voltage_in_kilovolts=300.0,
                precompute_mode="all",
            ),
            "pose": cxs.EulerAnglePose(
                offset_x_in_angstroms=jnp.linspace(-4.0, 4.0, N_IMAGES),
                offset_y_in_angstroms=jnp.linspace(3.0, -3.0, N_IMAGES),
                phi_angle=jnp.zeros(N_IMAGES),
                theta_angle=jnp.zeros(N_IMAGES),
                psi_angle=jnp.linspace(-170.0, 170.0, N_IMAGES),
            ),
            "transfer_theory": cxs.ContrastTransferTheory(
                ctf=cxs.AstigmaticCTF(
                    defocus_in_angstroms=jnp.full((N_IMAGES,), 10000.0),
                    astigmatism_in_angstroms=jnp.zeros(N_IMAGES),
                    astigmatism_angle=jnp.zeros(N_IMAGES),
                ),
                amplitude_contrast_ratio=jnp.full((N_IMAGES,), 0.1),
            ),
        }
    )

    simulate_particle_stack(
        dataset=RelionParticleDataset(
            parameter_file,
            path_to_relion_project=project,
            mode="w",
            mrcfile_options={"overwrite": True},
        ),
        simulate_fn=lambda params, _, per_particle: jr.normal(
            per_particle[0], params["image_config"].shape
        ),
        constant_args=None,
        per_particle_args=(jr.split(jr.key(0), N_IMAGES),),
        images_per_file=N_IMAGES,
        batch_size=1,
        overwrite=True,
    )
    return RelionParticleDataset.load(
        path_to_starfile=path_to_starfile, path_to_relion_project=project
    )


@pytest.fixture(scope="module")
def preprocessor() -> DatasetPreprocessor:
    return DatasetPreprocessor()


@pytest.fixture(scope="module")
def data(dataset, preprocessor):
    """Every image at once, the reference the streamed path must reproduce."""
    return preprocessor.extract_data(
        dataset, np.arange(N_IMAGES), None, None, n_images_in_parallel=N_IN_PARALLEL
    )


@pytest.fixture(scope="module")
def labels() -> np.ndarray:
    return np.arange(N_IMAGES, dtype=np.int32) % N_CLASSES


@pytest.fixture(scope="module")
def solution_path(tmp_path_factory, labels) -> pathlib.Path:
    path = tmp_path_factory.mktemp("results") / "final_solution.npz"
    np.savez(
        path,
        assignments=labels,
        angles=np.linspace(-150.0, 150.0, N_IMAGES).astype(np.float32),
        shifts=np.linspace(-3.0, 3.0, 2 * N_IMAGES)
        .astype(np.float32)
        .reshape(N_IMAGES, 2),
        class_averages_lhs=np.zeros((N_CLASSES, 1, 1), np.complex64),
        class_averages_rhs=np.zeros((N_CLASSES, 1, 1), np.complex64),
    )
    return path


@pytest.fixture(scope="module")
def csparc_path(tmp_path_factory, labels) -> pathlib.Path:
    """A stand-in `_particles.cs`, with the field names and dtypes of a real one."""
    path = tmp_path_factory.mktemp("csparc") / "J1_020_particles.cs.npy"
    dtype = np.dtype(
        [
            ("uid", "<u8"),
            ("alignments2D/class", "<u4"),
            ("alignments2D/shift", "<f4", (2,)),
            ("alignments2D/pose", "<f4"),
        ]
    )
    array = np.zeros(N_IMAGES, dtype=dtype)
    array["uid"] = np.arange(N_IMAGES)
    array["alignments2D/class"] = labels.astype(np.uint32)
    array["alignments2D/shift"] = np.linspace(-2.0, 2.0, 2 * N_IMAGES).reshape(
        N_IMAGES, 2
    )
    array["alignments2D/pose"] = np.linspace(-3.0, 3.0, N_IMAGES)
    np.save(path, array, allow_pickle=False)
    return path


def _rel_err(actual, reference) -> float:
    actual, reference = np.asarray(actual), np.asarray(reference)
    return float(np.abs(actual - reference).max() / (np.abs(reference).max() + 1e-30))


def _average_all_at_once(data, carry):
    return Class2DAveraging(n_classes=N_CLASSES)(
        data, carry, ROTATION_OPTIONS, n_images_in_parallel=N_IN_PARALLEL
    )


def _mode_kwargs(mode, csparc_path, solution_path, labels):
    return {
        "csparc": dict(mode="csparc", path_to_results=csparc_path),
        "hartigan_2dclass": dict(mode="hartigan_2dclass", path_to_results=solution_path),
        "starfile": dict(mode="starfile", labels=labels),
    }[mode]


def _reference_carry(mode, dataset, data, csparc_path, solution_path, labels):
    if mode == "csparc":
        return init_carry_from_csparc_results(csparc_path, data, N_CLASSES)
    if mode == "hartigan_2dclass":
        return init_carry_from_solution(solution_path, data, N_CLASSES)
    return init_carry_from_true_labels(dataset, labels, data, N_CLASSES)


# --------------------------------------------------------------------------- #
# Streaming reproduces the all-at-once result.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mode", ["csparc", "hartigan_2dclass", "starfile"])
def test_streamed_build_matches_all_at_once(
    mode, dataset, preprocessor, data, csparc_path, solution_path, labels
):
    """Five batches of the same images must accumulate to one batch of all of them."""
    reference = _average_all_at_once(
        data, _reference_carry(mode, dataset, data, csparc_path, solution_path, labels)
    )
    streamed = build_carry_from_results(
        preprocessor,
        dataset,
        N_CLASSES,
        batch_size=3,
        n_images_in_parallel=N_IN_PARALLEL,
        computes_whitening_filter=False,
        show_progress=False,
        **_mode_kwargs(mode, csparc_path, solution_path, labels),
    )

    for key in ("assignments", "angles", "shifts", "class_populations", "data_indices"):
        assert np.array_equal(np.asarray(streamed[key]), np.asarray(reference[key])), key
    for side in ("lhs", "rhs"):
        actual = getattr(streamed["class_averages"], side)
        expected = getattr(reference["class_averages"], side)
        assert _rel_err(actual, expected) < REL_TOL, side


@pytest.mark.parametrize("batch_size", [1, 5, 7, N_IMAGES, N_IMAGES + 4])
def test_batch_size_does_not_change_the_result(
    batch_size, dataset, preprocessor, data, labels
):
    """No image is dropped or counted twice, whatever the batch size.

    5 and 7 do not divide 12, so the final batch is short; N_IMAGES + 4 is a
    single oversized batch.
    """
    reference = _average_all_at_once(
        data, init_carry_from_true_labels(dataset, labels, data, N_CLASSES)
    )
    streamed = build_carry_from_results(
        preprocessor,
        dataset,
        N_CLASSES,
        mode="starfile",
        labels=labels,
        batch_size=batch_size,
        n_images_in_parallel=N_IN_PARALLEL,
        computes_whitening_filter=False,
        show_progress=False,
    )
    assert int(streamed["class_populations"].sum()) == N_IMAGES
    assert (
        _rel_err(streamed["class_averages"].rhs, reference["class_averages"].rhs)
        < REL_TOL
    )


def test_streamed_loss_matches_all_at_once(dataset, preprocessor, data, labels):
    """The loss sums over batches because the class averages are fixed throughout."""
    reference = _average_all_at_once(
        data, init_carry_from_true_labels(dataset, labels, data, N_CLASSES)
    )
    expected = float(
        compute_kmeans_loss(data, reference, ROTATION_OPTIONS, N_IN_PARALLEL)
    )
    streamed = compute_kmeans_loss_in_batches(
        preprocessor,
        dataset,
        reference,
        N_CLASSES,
        batch_size=5,
        n_images_in_parallel=N_IN_PARALLEL,
        show_progress=False,
    )
    assert expected > 0.0
    assert abs(streamed - expected) / expected < REL_TOL


# --------------------------------------------------------------------------- #
# Refusals.
# --------------------------------------------------------------------------- #
def test_centering_is_refused(dataset, preprocessor, labels):
    """Per-batch centering would use each batch's own partial centre of mass."""
    with pytest.raises(ValueError, match="streaming"):
        build_carry_from_results(
            preprocessor,
            dataset,
            N_CLASSES,
            mode="starfile",
            labels=labels,
            centers_rhs=True,
            show_progress=False,
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (dict(mode="starfile"), "labels"),
        (dict(mode="csparc"), "path_to_results"),
        (dict(mode="hartigan_2dclass"), "path_to_results"),
        (dict(mode="not_a_mode", path_to_results="x"), "Unknown mode"),
    ],
)
def test_missing_or_unknown_mode_arguments_raise(kwargs, match, dataset, preprocessor):
    with pytest.raises(ValueError, match=match):
        build_carry_from_results(
            preprocessor, dataset, N_CLASSES, show_progress=False, **kwargs
        )


def test_result_covering_different_particles_raises(
    dataset, preprocessor, tmp_path, labels
):
    """A result of the wrong length cannot be lined up with the dataset."""
    path = tmp_path / "final_solution.npz"
    short = N_IMAGES - 3
    np.savez(
        path,
        assignments=labels[:short],
        angles=np.zeros(short, np.float32),
        shifts=np.zeros((short, 2), np.float32),
        class_averages_lhs=np.zeros((N_CLASSES, 1, 1), np.complex64),
        class_averages_rhs=np.zeros((N_CLASSES, 1, 1), np.complex64),
    )
    with pytest.raises(ValueError, match=f"{short} particles"):
        build_carry_from_results(
            preprocessor,
            dataset,
            N_CLASSES,
            mode="hartigan_2dclass",
            path_to_results=path,
            show_progress=False,
        )
