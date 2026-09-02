"""Build a `Class2DCarry` from a classification result that already exists.

A finished 2D classification -- one of this package's own runs, a cryoSPARC job,
or a known ground-truth labelling -- is just a set of per-image assignments,
in-plane angles and shifts. To score or re-average such a result with this
package's tools (`Class2DToolbox.average`, `Class2DToolbox.compute_kmeans_loss`,
`convert_class_averages_to_array`) it has to be wrapped in a `Class2DCarry`
first, and foreign results have to be converted into this package's pose
conventions on the way in. These functions do that.

Every initializer takes the `Class2DData` the carry will be paired with and
derives the box shape, pixel size and default `data_indices` from it, so the
carry cannot disagree with the images it is scored against.

The class averages are left zeroed: they are placeholders for
`Class2DToolbox.average`, which rebuilds `lhs`/`rhs` from the poses and ignores
whatever it was handed. That is the point of this module -- it lets a run be
re-averaged at a box size other than the one it was fitted at (the sweeps run
downsampled, the losses are reported at full resolution). To *restart* a run at
its own box size, keeping its learned averages, use
`hartigan_2dclass._2dclass._utils.load_carry_from_checkpoint` instead.
"""

import pathlib

import jax.numpy as jnp
import numpy as np
import pandas as pd
from cryojax.jax_util import NDArrayLike
from cryospax import RelionParticleDataset
from jaxtyping import Array, Int

from hartigan_2dclass._2dclass_util._postprocessing import (
    _check_carry_shapes,
    _count_class_populations,
)
from hartigan_2dclass.core import Class2DAverage, Class2DCarry, Class2DData


# Fields of a cryoSPARC 2D classification `J<n>_<iter>_particles.cs` file. The
# raw structured array already stores these at the shapes we want -- class as
# (n,) uint32, shift as (n, 2) float32, pose as (n,) float32 -- so they are read
# directly rather than through `csparc_array_to_dataframe`.
_CSPARC_CLASS_FIELD = "alignments2D/class"
_CSPARC_SHIFT_FIELD = "alignments2D/shift"
_CSPARC_POSE_FIELD = "alignments2D/pose"


def empty_class_averages(n_classes: int, data: Class2DData) -> Class2DAverage:
    """Zeroed class averages, shaped for `data`.

    A placeholder to complete a `Class2DCarry`; `Class2DToolbox.average` fills
    the real values in from the carry's assignments and poses.

    The shape is taken from `data["images_fft"]` rather than from
    `data["image_config"].shape`: the averages accumulate per class over the
    *Fourier* images, so they are `(n_classes, y_dim, x_dim // 2 + 1)` while
    `image_config.shape` is the real-space `(y_dim, x_dim)`. Reading it off the
    data is also immune to the downsampling and padding `DatasetPreprocessor`
    may have applied.

    **Arguments:**

    - `n_classes`: Number of classes.
    - `data`: The data the carry will be paired with.

    **Returns:**

    A `Class2DAverage` of zeros with `lhs` and `rhs` of shape
    `(n_classes, y_dim, x_dim // 2 + 1)`.
    """
    shape = (n_classes, *data["images_fft"].shape[1:])
    return Class2DAverage(
        lhs=jnp.zeros(shape, dtype=jnp.complex64),
        rhs=jnp.zeros(shape, dtype=jnp.complex64),
    )


def csparc_array_to_dataframe(csparc_array: np.ndarray) -> pd.DataFrame:
    """Convert a cryoSPARC `.cs` structured array into a `pandas.DataFrame`.

    A `.cs` file loads with `numpy.load` as a structured array of named fields.
    Byte-string fields are decoded to `str`, and fields with more than one value
    per particle (e.g. `alignments2D/shift`) become a column of arrays.

    **Arguments:**

    - `csparc_array`: The array returned by `numpy.load(path_to_cs_file)`.

    **Returns:**

    A dataframe with one column per field of the structured array.
    """
    names = csparc_array.dtype.names
    if names is None:
        raise OSError(
            "Tried to read a CryoSPARC file, but it did not contain a structured "
            "array of named fields."
        )
    columns = {}
    for name in names:
        values = csparc_array[name]
        # Handle byte strings
        if values.dtype.kind == "S":
            values = np.char.decode(values, "utf-8")
        # Handle multi-dimensional fields (stored as a column of arrays)
        columns[name] = list(values) if values.ndim > 1 else values

    return pd.DataFrame(columns)


def init_carry_from_solution(
    path: str | pathlib.Path,
    data: Class2DData,
    n_classes: int,
    *,
    data_indices: Int[Array, " n_images"] | None = None,
) -> Class2DCarry:
    """Carry holding a saved run's assignments, angles and shifts.

    Reads an `it_<i>_quantities.npz` / `final_solution.npz` checkpoint written by
    a fit. The stored class averages are *not* read -- they belong to the box
    size the run was fitted at, and are replaced by zeroed placeholders shaped
    for `data` so the result can be re-averaged at a different resolution. Use
    `hartigan_2dclass._2dclass._utils.load_carry_from_checkpoint` when you want
    the stored averages back instead.

    **Arguments:**

    - `path`: Path to the checkpoint `.npz`.
    - `data`: The data the carry will be paired with.
    - `n_classes`: Number of classes.
    - `data_indices`: Which dataset particle each row refers to. Defaults to the
        checkpoint's own `data_indices` (or the older `subset_indices`) if it
        stores them, and otherwise to `arange(n_images)`.

    **Returns:**

    A `Class2DCarry` with zeroed `class_averages`.
    """
    assignments, angles, shifts, stored_indices = _read_solution_poses(path)
    if data_indices is None:
        data_indices = stored_indices
    return _build_carry(data, n_classes, assignments, angles, shifts, data_indices)


def init_carry_from_csparc_results(
    path: str | pathlib.Path,
    data: Class2DData,
    n_classes: int,
    *,
    data_indices: Int[Array, " n_images"] | None = None,
) -> Class2DCarry:
    """Carry holding a cryoSPARC job's classes and poses, in this package's conventions.

    Reads a `J<n>_<iter>_particles.cs` file from a cryoSPARC 2D classification
    job. Shifts come out of cryoSPARC in pixels and with the opposite sign; the
    in-plane angle is in radians and measured the other way round.

    **Arguments:**

    - `path`: Path to the job's `_particles.cs` file.
    - `data`: The data the carry will be paired with. Its `image_config`
        supplies the pixel size the shifts are converted with, so it must be the
        data these results will actually be scored against.
    - `n_classes`: Number of classes.
    - `data_indices`: Which dataset particle each row refers to. Defaults to
        `arange(n_images)`.

    **Returns:**

    A `Class2DCarry` with zeroed `class_averages`.
    """
    assignments, angles, shifts = _read_csparc_poses(
        path, data["image_config"].pixel_size
    )
    return _build_carry(data, n_classes, assignments, angles, shifts, data_indices)


def init_carry_from_true_labels(
    relion_dataset: RelionParticleDataset,
    labels: NDArrayLike,
    data: Class2DData,
    n_classes: int,
    *,
    data_indices: Int[Array, " n_images"] | None = None,
) -> Class2DCarry:
    """Carry pairing a known labelling with the poses recorded in the starfile.

    Used to score the ground-truth clustering of a simulated dataset, which is
    the reference a run's k-means loss is compared against. Nothing requires
    `labels` to *be* the ground truth -- any labelling of the same particles
    works, as long as it is ordered the same way as the starfile.

    **Arguments:**

    - `relion_dataset`: The dataset whose starfile holds the poses
        (`rlnAnglePsi`, `rlnOriginXAngst`, `rlnOriginYAngst`). Read through
        `particle_data` or `starfile_data`, whichever this cryospax exposes.
    - `labels`: Class label per particle, in starfile order.
    - `data`: The data the carry will be paired with.
    - `n_classes`: Number of classes.
    - `data_indices`: Which dataset particle each row refers to. Defaults to
        `arange(n_images)`.

    **Returns:**

    A `Class2DCarry` with zeroed `class_averages`.
    """
    assignments, angles, shifts = _read_starfile_poses(relion_dataset, labels)
    return _build_carry(data, n_classes, assignments, angles, shifts, data_indices)


# --------------------------------------------------------------------------- #
# Reading the poses out of each kind of result.
#
# These are the half of each initializer above that does not need a
# `Class2DData`. `hartigan_2dclass.utils.build_carry_from_results` streams over
# a dataset one batch at a time and so has no single `Class2DData` to hand, but
# must apply exactly the same conventions; keeping the conversions here is what
# stops the two paths from drifting apart.
# --------------------------------------------------------------------------- #
def _read_solution_poses(
    path: str | pathlib.Path,
) -> tuple[Array, Array, Array, Int[Array, " n_images"] | None]:
    """`(assignments, angles, shifts, data_indices)` from a saved checkpoint.

    `data_indices` is `None` when the checkpoint stores neither `data_indices`
    nor the older `subset_indices`.
    """
    with np.load(path) as results:
        assignments = jnp.asarray(results["assignments"])
        angles = jnp.asarray(results["angles"])
        shifts = jnp.asarray(results["shifts"])

        data_indices = None
        for key in ("data_indices", "subset_indices"):
            if key in results:
                data_indices = jnp.asarray(results[key], dtype=jnp.int32)
                break

    return assignments, angles, shifts, data_indices


def _read_csparc_poses(
    path: str | pathlib.Path, pixel_size: float
) -> tuple[Array, Array, Array]:
    """`(assignments, angles, shifts)` from a cryoSPARC `_particles.cs` file.

    `pixel_size` must be that of the data the poses will be used with -- it is
    what the shifts are converted from pixels with, so downsampling changes it.
    """
    csparc_array = np.load(path)

    # uint32 in the file; the -1 "unassigned" convention needs a signed dtype.
    assignments = jnp.asarray(csparc_array[_CSPARC_CLASS_FIELD], dtype=jnp.int32)

    shifts = jnp.asarray(csparc_array[_CSPARC_SHIFT_FIELD], dtype=float)
    shifts = -shifts * pixel_size  # pixels -> Angstroms

    angles = jnp.degrees(jnp.asarray(csparc_array[_CSPARC_POSE_FIELD], dtype=float))
    angles = _to_inplane_angle_convention(angles)

    return assignments, angles, shifts


def _read_starfile_poses(
    relion_dataset: RelionParticleDataset, labels: NDArrayLike
) -> tuple[Array, Array, Array]:
    """`(assignments, angles, shifts)` from `labels` plus the starfile's poses."""
    particles = _particle_data(relion_dataset)

    # The starfile columns are float64. The wrap is done at that precision and
    # only then handed to jax, which narrows to float32 under the default config;
    # narrowing first would cost about an order of magnitude of accuracy for free.
    angles = jnp.asarray(
        _to_inplane_angle_convention(
            np.asarray(particles["rlnAnglePsi"].values, dtype=float)
        )
    )
    shifts = jnp.asarray(
        np.stack(
            [
                -np.asarray(particles["rlnOriginXAngst"].values, dtype=float),
                -np.asarray(particles["rlnOriginYAngst"].values, dtype=float),
            ],
            axis=1,
        )
    )
    return jnp.asarray(labels, dtype=jnp.int32), angles, shifts


def _particle_data(relion_dataset: RelionParticleDataset) -> pd.DataFrame:
    """The starfile's particle block, across cryospax versions.

    `cryospax==0.2.1` (this package's pin) exposes it as `particle_data`; newer
    versions expose the whole starfile as `starfile_data`, keyed by block. Both
    are accepted so a carry can be built under either.
    """
    parameter_file = relion_dataset.parameter_file
    if hasattr(parameter_file, "particle_data"):
        return parameter_file.particle_data
    return parameter_file.starfile_data["particles"]


def _to_inplane_angle_convention(angles_in_degrees: NDArrayLike) -> NDArrayLike:
    """Reflect an in-plane angle into this package's convention and wrap it.

    Both cryoSPARC and RELION measure the in-plane rotation the other way round
    from the convention here, so the angle is reflected about 180 degrees and
    then wrapped back into the half-open range [-180, 180) -- an angle landing
    exactly on 180 comes back as -180, which is the same rotation.
    """
    angles = -angles_in_degrees + 180
    return ((angles + 180) % 360) - 180


def _build_carry(
    data: Class2DData,
    n_classes: int,
    assignments: Array,
    angles: Array,
    shifts: Array,
    data_indices: Int[Array, " n_images"] | None,
) -> Class2DCarry:
    """Assemble the per-image state into a carry, with zeroed class averages."""
    n_images = data["images_fft"].shape[0]
    if data_indices is None:
        data_indices = jnp.arange(n_images, dtype=jnp.int32)
    elif data_indices.shape != (n_images,):
        raise ValueError(
            f"`data_indices` has shape {data_indices.shape}, expected {(n_images,)}, "
            f"the number of images in `data`."
        )

    carry = Class2DCarry(
        data_indices=data_indices,
        assignments=assignments,
        angles=angles,
        shifts=shifts,
        class_averages=empty_class_averages(n_classes, data),
        class_populations=_count_class_populations(assignments, n_classes),
    )
    _check_carry_shapes(carry, n_images)
    return carry
