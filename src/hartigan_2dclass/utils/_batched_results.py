"""Build and score a `Class2DCarry` for a dataset too large to hold in memory.

`hartigan_2dclass.utils.init_carry_from_solution` and its siblings need a
`Class2DData` holding every image at once. Real datasets do not fit: 110k
particles at box 128, padded to 256 by `DatasetPreprocessor`, is about 29 GB of
`images_fft` and another 14.5 GB of `ctfs`.

Only the images are large. The per-image carry fields are a couple of megabytes
at that scale and the class averages a few tens, so the work can be streamed:
extract one batch of images, accumulate its contribution to the class averages,
drop it, repeat. This is exact rather than approximate, because the two
quantities involved are both plain sums over images --

* `lhs` and `rhs` are accumulated per class by `Class2DAveraging`, so the
  batches simply add; and
* the k-means loss is a sum of per-image residuals against *fixed* class
  averages, so a second pass over the batches sums to the same total.

The loop here is the one in
`hartigan_2dclass._2dclass._compute_final_classes.compute_final_classes`,
minus the re-assignment step: the assignments and poses come from a result that
already exists rather than being re-estimated.
"""

import pathlib
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np
from cryojax.jax_util import NDArrayLike
from cryospax import RelionParticleDataset
from jaxtyping import Array, Float
from tqdm import tqdm

from hartigan_2dclass._2dclass._utils import take_carry_images
from hartigan_2dclass._2dclass_util._averaging_tool import Class2DAveraging
from hartigan_2dclass._2dclass_util._data_preprocessing import DatasetPreprocessor
from hartigan_2dclass._2dclass_util._loss import compute_kmeans_loss
from hartigan_2dclass._2dclass_util._postprocessing import _count_class_populations
from hartigan_2dclass._2dclass_util.toolbox import ROTATION_OPTIONS
from hartigan_2dclass.core import Class2DAverage, Class2DCarry, Class2DData

from ._carry_from_results import (
    _read_csparc_poses,
    _read_solution_poses,
    _read_starfile_poses,
)


ResultMode = Literal["csparc", "hartigan_2dclass", "starfile"]

_CENTERS_RHS_MESSAGE = (
    "`centers_rhs=True` cannot be done in a streaming pass. Centering needs each "
    "class' centre of mass over ALL images before the rhs is re-accumulated at the "
    "corrected shifts, so batching it would centre every batch against its own "
    "partial centre of mass -- a wrong answer rather than a slow one. Build the "
    "carry uncentred here, or use `Class2DToolbox.average(..., centers_rhs=True)` "
    "on data small enough to hold at once."
)


def build_carry_from_results(
    dataset_preprocessor: DatasetPreprocessor,
    relion_dataset: RelionParticleDataset,
    n_classes: int,
    *,
    mode: ResultMode,
    path_to_results: str | pathlib.Path | None = None,
    labels: NDArrayLike | None = None,
    batch_size: int = 5000,
    n_images_in_parallel: int = 200,
    downsample_box_size: int | None = None,
    whitening_filter: Float[Array, "y_dim x_dim"] | None = None,
    computes_whitening_filter: bool = True,
    rotation_options: dict[str, Any] | None = None,
    centers_rhs: bool = False,
    show_progress: bool = True,
) -> Class2DCarry:
    """Build a carry from an existing result, streaming the dataset in batches.

    The poses are read once (they are small), then the images are extracted
    `batch_size` at a time and each batch's contribution to the class averages is
    accumulated. Peak memory is set by `batch_size`, not by the dataset size.

    The returned carry is complete and centred on nothing: it holds every image's
    assignment and pose, and class averages accumulated over the whole dataset,
    exactly as if `Class2DToolbox.average` had been called on all of it at once.

    **Arguments:**

    - `dataset_preprocessor`: Supplies `extract_data`; also fixes the padding and
        masking, so it must be configured the way the result was produced.
    - `relion_dataset`: The particles, in the order the result refers to them.
    - `n_classes`: Number of classes.
    - `mode`: Where the assignments and poses come from. `"csparc"` reads a
        `J<n>_<iter>_particles.cs` file, `"hartigan_2dclass"` a
        `final_solution.npz` / `it_<i>_quantities.npz` checkpoint, and
        `"starfile"` pairs `labels` with the poses in the starfile itself.
    - `path_to_results`: The result file. Required except in `"starfile"` mode.
    - `labels`: Class label per particle, in starfile order. `"starfile"` mode
        only, where it is required.
    - `batch_size`: Images extracted at once. The main memory knob.
    - `n_images_in_parallel`: Inner vmap width used within a batch.
    - `downsample_box_size`: Box size to evaluate at. `None` is full resolution.
    - `whitening_filter`: As returned by
        `DatasetPreprocessor.compute_whitening_filter`, which already streams.
        Pass it to reuse one filter across several calls and the matching
        `compute_kmeans_loss_in_batches`; when given, `computes_whitening_filter`
        is ignored.
    - `computes_whitening_filter`: Without a `whitening_filter`, compute one here
        if `True`, or skip whitening if `False`.
    - `rotation_options`: Defaults to the package's `ROTATION_OPTIONS`.
    - `centers_rhs`: Must be `False`; `True` raises, see below.
    - `show_progress`: Show a per-batch progress bar.

    **Returns:**

    A `Class2DCarry` covering the whole dataset, with accumulated
    `class_averages`.

    **Raises:**

    `ValueError` if `centers_rhs=True`, which a streaming pass cannot do
    correctly, or if the arguments the chosen `mode` needs are missing.
    """
    if centers_rhs:
        raise ValueError(_CENTERS_RHS_MESSAGE)
    if rotation_options is None:
        rotation_options = ROTATION_OPTIONS

    if whitening_filter is None and computes_whitening_filter:
        whitening_filter = dataset_preprocessor.compute_whitening_filter(
            relion_dataset, n_images_in_parallel=n_images_in_parallel
        )

    n_images = len(relion_dataset)

    # A two-image extract, purely to learn the Fourier shape the averages
    # accumulate into and the pixel size the cryoSPARC shifts convert with. Both
    # depend on `downsample_box_size` and the preprocessor's padding, so neither
    # can be read off the raw starfile.
    probe = _extract(
        dataset_preprocessor,
        relion_dataset,
        np.arange(min(2, n_images)),
        downsample_box_size,
        whitening_filter,
        n_images_in_parallel=min(2, n_images),
    )
    fourier_shape = probe["images_fft"].shape[1:]
    pixel_size = probe["image_config"].pixel_size
    del probe

    assignments, angles, shifts, data_indices = _read_poses(
        mode, relion_dataset, n_classes, path_to_results, labels, pixel_size
    )
    if assignments.shape[0] != n_images:
        raise ValueError(
            f"The result holds {assignments.shape[0]} particles but "
            f"`relion_dataset` holds {n_images}. They must describe the same "
            f"particles, in the same order."
        )
    if data_indices is None:
        data_indices = jnp.arange(n_images, dtype=jnp.int32)

    zeros = jnp.zeros((n_classes, *fourier_shape), dtype=jnp.complex64)
    carry = Class2DCarry(
        data_indices=data_indices,
        assignments=assignments,
        angles=angles,
        shifts=shifts,
        class_averages=Class2DAverage(lhs=zeros, rhs=zeros),
        class_populations=_count_class_populations(assignments, n_classes),
    )

    averaging = Class2DAveraging(n_classes=n_classes)
    lhs, rhs = zeros, zeros
    for start, stop in _batches(n_images, batch_size, show_progress, "Building carry"):
        data = _extract(
            dataset_preprocessor,
            relion_dataset,
            np.asarray(data_indices[start:stop]),
            downsample_box_size,
            whitening_filter,
            n_images_in_parallel=n_images_in_parallel,
        )
        batch = averaging(
            data,
            take_carry_images(carry, start, stop, n_classes),
            rotation_options,
            centers_rhs=False,
            n_images_in_parallel=n_images_in_parallel,
        )
        lhs = lhs + batch["class_averages"].lhs
        rhs = rhs + batch["class_averages"].rhs

    return Class2DCarry(
        data_indices=carry["data_indices"],
        assignments=carry["assignments"],
        angles=carry["angles"],
        shifts=carry["shifts"],
        class_averages=Class2DAverage(lhs=lhs, rhs=rhs),
        class_populations=carry["class_populations"],
    )


def compute_kmeans_loss_in_batches(
    dataset_preprocessor: DatasetPreprocessor,
    relion_dataset: RelionParticleDataset,
    carry: Class2DCarry,
    n_classes: int,
    *,
    batch_size: int = 5000,
    n_images_in_parallel: int = 200,
    downsample_box_size: int | None = None,
    whitening_filter: Float[Array, "y_dim x_dim"] | None = None,
    rotation_options: dict[str, Any] | None = None,
    show_progress: bool = True,
) -> float:
    """The k-means loss of `carry`, streaming the dataset in batches.

    The loss is a sum of per-image squared residuals against the class averages,
    which are held fixed throughout, so summing the per-batch losses gives the
    same number as scoring every image at once -- this is exact, not an estimate.

    Pass the same `dataset_preprocessor`, `downsample_box_size` and
    `whitening_filter` the carry was built with; the loss compares images to
    class averages and is meaningless if the two came from different extractions.

    **Arguments:**

    - `dataset_preprocessor`: Supplies `extract_data`.
    - `relion_dataset`: The particles, in the order `carry` refers to them.
    - `carry`: A carry with class averages already accumulated, e.g. from
        `build_carry_from_results`.
    - `n_classes`: Number of classes.
    - `batch_size`: Images extracted at once.
    - `n_images_in_parallel`: Inner vmap width used within a batch.
    - `downsample_box_size`: Box size to evaluate at. `None` is full resolution.
    - `whitening_filter`: The filter the carry was built with.
    - `rotation_options`: Defaults to the package's `ROTATION_OPTIONS`.
    - `show_progress`: Show a per-batch progress bar.

    **Returns:**

    The total k-means loss.
    """
    if rotation_options is None:
        rotation_options = ROTATION_OPTIONS

    n_images = carry["data_indices"].shape[0]
    data_indices = np.asarray(carry["data_indices"])

    total = 0.0
    for start, stop in _batches(n_images, batch_size, show_progress, "Computing loss"):
        data = _extract(
            dataset_preprocessor,
            relion_dataset,
            data_indices[start:stop],
            downsample_box_size,
            whitening_filter,
            n_images_in_parallel=n_images_in_parallel,
        )
        # `take_carry_images` keeps `class_averages` whole while slicing the
        # per-image rows, which is exactly what scoring a batch needs.
        total += float(
            compute_kmeans_loss(
                data,
                take_carry_images(carry, start, stop, n_classes),
                rotation_options,
                n_images_in_parallel,
            )
        )
    return total


def _read_poses(
    mode: ResultMode,
    relion_dataset: RelionParticleDataset,
    n_classes: int,
    path_to_results: str | pathlib.Path | None,
    labels: NDArrayLike | None,
    pixel_size: float,
) -> tuple[Array, Array, Array, Array | None]:
    """Dispatch to the reader for `mode`, checking it got the arguments it needs."""
    if mode == "starfile":
        if labels is None:
            raise ValueError('`mode="starfile"` needs `labels`.')
        return (*_read_starfile_poses(relion_dataset, labels), None)

    if path_to_results is None:
        raise ValueError(f'`mode="{mode}"` needs `path_to_results`.')
    if mode == "csparc":
        return (*_read_csparc_poses(path_to_results, pixel_size), None)
    if mode == "hartigan_2dclass":
        return _read_solution_poses(path_to_results)

    raise ValueError(
        f"Unknown mode {mode!r}; expected one of "
        f'"csparc", "hartigan_2dclass", "starfile".'
    )


def _extract(
    dataset_preprocessor: DatasetPreprocessor,
    relion_dataset: RelionParticleDataset,
    indices: NDArrayLike,
    downsample_box_size: int | None,
    whitening_filter: Float[Array, "y_dim x_dim"] | None,
    *,
    n_images_in_parallel: int,
) -> Class2DData:
    return dataset_preprocessor.extract_data(
        relion_dataset,
        indices,
        downsample_box_size,
        whitening_filter,
        n_images_in_parallel=n_images_in_parallel,
    )


def _batches(n_images: int, batch_size: int, show_progress: bool, desc: str):
    """`(start, stop)` for each batch; the last one is short unless it divides."""
    if batch_size < 1:
        raise ValueError(f"`batch_size` must be at least 1, got {batch_size}.")
    starts = range(0, n_images, batch_size)
    if show_progress:
        starts = tqdm(starts, desc=desc, unit="batch")
    for start in starts:
        yield start, min(start + batch_size, n_images)
