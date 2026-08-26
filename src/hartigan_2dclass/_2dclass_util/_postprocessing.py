"""Post-processing for a finished 2D classification run.

The main entry point is `align_to_assigned_classes`, which takes the solution of a
(typically downsampled) run and refines it at full resolution: every image is
re-aligned to the centroid it is *already* assigned to, and the class averages are
then rebuilt from those refined poses. Assignments are never changed.
"""

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from cryospax import RelionParticleDataset
from jaxtyping import Array, Complex, Float, Int
from tqdm import tqdm

from hartigan_2dclass.core import Class2DAverage, Class2DCarry
from hartigan_2dclass.operators import FourierMask

from ._grid_search import LloydHierarchicalSE3Search
from .toolbox import Class2DToolbox


def align_to_assigned_classes(
    relion_dataset: RelionParticleDataset,
    carry: Class2DCarry,
    toolbox: Class2DToolbox,
    *,
    downsample_box_size: int | None = None,
    whitening_filter: Float[Array, "y_dim x_dim"] | None = None,
    grid_search: LloydHierarchicalSE3Search | None = None,
    rotation_options: dict[str, Any] | None = None,
    n_images_in_parallel: int | None = None,
    n_angles_in_parallel: int | None = None,
    extraction_batch_size: int = 1000,
    show_progress: bool = True,
) -> Class2DCarry:
    """Re-align each image to its assigned centroid, then rebuild the averages.

    Refines a finished solution at a higher resolution than it was computed at.
    The class *assignments* in `carry` are taken as fixed: for each image only the
    in-plane rotation and shift are re-optimised, against the single class average
    it belongs to, using the Lloyd hierarchical SE(3) grid search. Once every
    image has a refined pose the class averages are recomputed from scratch at the
    new resolution.

    Images are drawn from `relion_dataset` using `carry["data_indices"]`, so the
    carry does not have to cover the dataset in order (e.g. it may be the state of
    a minibatch run).

    **Arguments:**

    - `relion_dataset`: The dataset the carry's `data_indices` point into.
    - `carry`: The solution to refine. Its `assignments` are kept; `angles`,
      `shifts` and `class_averages` are replaced in the returned carry.
    - `toolbox`: Used to extract and preprocess images (windowing, padding,
      normalisation, CTFs, mask) and to accumulate the class averages. Its
      settings also supply the defaults for the keyword arguments below.
    - `downsample_box_size`: Box size to extract at. The default of `None` means
      no downsampling, i.e. full resolution — the point of this function.
    - `whitening_filter`: Whitening filter at the dataset's native box size, as
      passed to `fit`. Must match what the run used, otherwise the refined poses
      will not be comparable to the ones in `carry`.
    - `grid_search`: Rotation/shift search to align with. Defaults to the
      toolbox's Lloyd grid search. Pass an explicit
      `LloydHierarchicalSE3Search` to widen the shift range or refine to a finer
      angular resolution than the run itself used.
    - `rotation_options`: `order`/`mode`/`cval` for the Fourier-space rotation
      operator. Defaults to the toolbox's.
    - `n_images_in_parallel`: Images vmapped at once within an extracted batch.
    - `n_angles_in_parallel`: Candidate angles vmapped at once per image.
    - `extraction_batch_size`: Images read from disk and held in memory at once.
      Full-resolution boxes are `padding_factor**2` times larger than the run's
      downsampled ones, so this is the knob to turn down if the GPU runs out of
      memory.
    - `show_progress`: Whether to draw progress bars.

    **Returns:**

    A new `Class2DCarry` with the same `data_indices` and `assignments`, refined
    `angles`/`shifts`, and `class_averages` recomputed at the extracted
    resolution. No re-centering is applied: the poses are measured against the
    existing centroids, so the class averages stay in their current frame.
    """
    if grid_search is None:
        grid_search = toolbox.assignment_tool["batch_lloyd"].grid_search
    if rotation_options is None:
        rotation_options = toolbox.rotation_options
    if n_images_in_parallel is None:
        n_images_in_parallel = toolbox.compute_settings["n_images_in_parallel"]
    if n_angles_in_parallel is None:
        n_angles_in_parallel = toolbox.compute_settings["n_angles_in_parallel"]

    n_classes = toolbox.n_classes
    data_indices = np.asarray(carry["data_indices"]).astype(int)
    n_images = data_indices.shape[0]
    _check_carry_shapes(carry, n_images)

    target_shape = _get_extracted_shape(relion_dataset, toolbox, downsample_box_size)
    dtype = carry["class_averages"].rhs.dtype

    # The centroids to align against must live on the same grid as the images we
    # are about to extract. If the run was downsampled they do not, so rebuild
    # them at the target resolution from the poses already in `carry` -- angles
    # are scale-free and shifts are in Angstroms, so both transfer directly.
    class_averages = carry["class_averages"]
    if tuple(class_averages.rhs.shape[-2:]) != target_shape:
        class_averages = _accumulate_class_averages(
            relion_dataset,
            toolbox,
            data_indices=data_indices,
            assignments=carry["assignments"],
            angles=carry["angles"],
            shifts=carry["shifts"],
            n_classes=n_classes,
            target_shape=target_shape,
            dtype=dtype,
            downsample_box_size=downsample_box_size,
            whitening_filter=whitening_filter,
            rotation_options=rotation_options,
            extraction_batch_size=extraction_batch_size,
            n_images_in_parallel=n_images_in_parallel,
            desc="Rebuilding class averages at target resolution",
            show_progress=show_progress,
        )

    # Align every image to its own centroid and accumulate the refreshed averages
    # in the same pass, so each batch is only read and preprocessed once.
    new_angles = np.asarray(carry["angles"]).copy()
    new_shifts = np.asarray(carry["shifts"]).copy()
    new_lhs = jnp.zeros((n_classes, *target_shape), dtype=dtype)
    new_rhs = jnp.zeros((n_classes, *target_shape), dtype=dtype)

    for batch in _iter_batches(
        n_images,
        extraction_batch_size,
        desc="Aligning images to assigned classes",
        show_progress=show_progress,
    ):
        data = toolbox.extract_data(
            relion_dataset=relion_dataset,
            indices=data_indices[batch],
            downsample_box_size=downsample_box_size,
            whitening_filter=whitening_filter,
        )
        assignments = carry["assignments"][batch]

        _, angles, shifts = _align_batch_to_assigned_classes(
            data["images_fft"],
            data["ctfs"],
            assignments,
            class_averages,
            data["image_config"],
            data["mask"],
            grid_search,
            rotation_options,
            n_images_in_parallel=n_images_in_parallel,
            n_angles_in_parallel=n_angles_in_parallel,
        )

        # An unassigned image (-1) has no centroid to align to; keep its old pose.
        is_assigned = assignments >= 0
        angles = jnp.where(is_assigned, angles, carry["angles"][batch])
        shifts = jnp.where(is_assigned[:, None], shifts, carry["shifts"][batch])
        new_angles[batch] = np.asarray(angles)
        new_shifts[batch] = np.asarray(shifts)

        batch_carry = toolbox.averaging_tool(
            data=data,
            carry=Class2DCarry(
                class_averages=Class2DAverage(lhs=new_lhs, rhs=new_rhs),
                data_indices=jnp.asarray(data_indices[batch], dtype=jnp.int32),
                assignments=assignments,
                angles=angles,
                shifts=shifts,
                class_populations=carry["class_populations"],
            ),
            rotation_options=rotation_options,
            centers_rhs=False,
            n_images_in_parallel=n_images_in_parallel,
        )
        new_lhs = new_lhs + batch_carry["class_averages"].lhs
        new_rhs = new_rhs + batch_carry["class_averages"].rhs

    return Class2DCarry(
        class_averages=Class2DAverage(lhs=new_lhs, rhs=new_rhs),
        data_indices=jnp.asarray(data_indices, dtype=jnp.int32),
        assignments=carry["assignments"],
        angles=jnp.asarray(new_angles),
        shifts=jnp.asarray(new_shifts),
        class_populations=_count_class_populations(carry["assignments"], n_classes),
    )


########################### alignment against one centroid ##############################


@eqx.filter_vmap(in_axes=(0, 0, 0, None, None, None, None, None, None))
def _align_image_to_assigned_class(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    assignment: Int[Array, ""],
    class_averages: Class2DAverage,
    image_config: BasicImageConfig,
    mask: FourierMask,
    grid_search: LloydHierarchicalSE3Search,
    rotation_options: dict[str, Any],
    n_angles_in_parallel: int,
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, " 2"]]:
    """Search rotation and shift for one image against the class it belongs to.

    Unlike the assignment step this scores a single centroid, not all of them, so
    the cost is `1 / n_classes` of a full Lloyd sweep.
    """
    # A negative (unassigned) index would silently wrap around to the last class;
    # clamp it here and discard the result for those images at the call site.
    safe_assignment = jnp.maximum(assignment, 0)
    class_average = Class2DAverage(
        lhs=class_averages.lhs[safe_assignment],
        rhs=class_averages.rhs[safe_assignment],
    )
    return grid_search.search(
        image_fft,
        ctf,
        class_average,
        image_config,
        rotation_options,
        mask,
        n_angles_in_parallel=n_angles_in_parallel,
    )


@eqx.filter_jit
def _align_batch_to_assigned_classes(
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    assignments: Int[Array, " n_images"],
    class_averages: Class2DAverage,
    image_config: BasicImageConfig,
    mask: FourierMask,
    grid_search: LloydHierarchicalSE3Search,
    rotation_options: dict[str, Any],
    *,
    n_images_in_parallel: int,
    n_angles_in_parallel: int,
) -> tuple[
    Float[Array, " n_images"], Float[Array, " n_images"], Float[Array, "n_images 2"]
]:
    return filter_bmap(
        lambda x: _align_image_to_assigned_class(
            x[0],
            x[1],
            x[2],
            class_averages,
            image_config,
            mask,
            grid_search,
            rotation_options,
            n_angles_in_parallel,
        ),
        xs=(images_fft, ctfs, assignments),
        batch_size=n_images_in_parallel,
    )


################################## helpers ##############################################


def _accumulate_class_averages(
    relion_dataset: RelionParticleDataset,
    toolbox: Class2DToolbox,
    *,
    data_indices: np.ndarray,
    assignments: Int[Array, " n_images"],
    angles: Float[Array, " n_images"],
    shifts: Float[Array, "n_images 2"],
    n_classes: int,
    target_shape: tuple[int, int],
    dtype: Any,
    downsample_box_size: int | None,
    whitening_filter: Float[Array, "y_dim x_dim"] | None,
    rotation_options: dict[str, Any],
    extraction_batch_size: int,
    n_images_in_parallel: int,
    desc: str,
    show_progress: bool,
) -> Class2DAverage:
    """Sum the per-image contributions of a fixed set of poses, batch by batch.

    `lhs`/`rhs` are plain sums over each class' members, so accumulating them
    across extraction batches is exact. Re-centering is deliberately not done
    here: a per-batch centre of mass is not the centre of mass of the class.
    """
    n_images = data_indices.shape[0]
    lhs = jnp.zeros((n_classes, *target_shape), dtype=dtype)
    rhs = jnp.zeros((n_classes, *target_shape), dtype=dtype)

    for batch in _iter_batches(
        n_images, extraction_batch_size, desc=desc, show_progress=show_progress
    ):
        data = toolbox.extract_data(
            relion_dataset=relion_dataset,
            indices=data_indices[batch],
            downsample_box_size=downsample_box_size,
            whitening_filter=whitening_filter,
        )
        batch_carry = toolbox.averaging_tool(
            data=data,
            carry=Class2DCarry(
                class_averages=Class2DAverage(lhs=lhs, rhs=rhs),
                data_indices=jnp.asarray(data_indices[batch], dtype=jnp.int32),
                assignments=assignments[batch],
                angles=angles[batch],
                shifts=shifts[batch],
                class_populations=jnp.zeros((n_classes,), dtype=jnp.int32),
            ),
            rotation_options=rotation_options,
            centers_rhs=False,
            n_images_in_parallel=n_images_in_parallel,
        )
        lhs = lhs + batch_carry["class_averages"].lhs
        rhs = rhs + batch_carry["class_averages"].rhs

    return Class2DAverage(lhs=lhs, rhs=rhs)


def _iter_batches(n_images: int, batch_size: int, *, desc: str, show_progress: bool):
    """Yield slices covering `n_images`, optionally wrapped in a progress bar."""
    if batch_size < 1:
        raise ValueError(f"`extraction_batch_size` must be >= 1, got {batch_size}.")
    starts = range(0, n_images, batch_size)
    if show_progress:
        starts = tqdm(starts, desc=desc, unit="batch")
    for start in starts:
        yield slice(start, min(start + batch_size, n_images))


def _get_extracted_shape(
    relion_dataset: RelionParticleDataset,
    toolbox: Class2DToolbox,
    downsample_box_size: int | None,
) -> tuple[int, int]:
    """Shape `extract_data` will return, i.e. the box after padding."""
    image_config = relion_dataset.parameter_file[0]["image_config"]
    shape = tuple(int(s) for s in image_config.shape)
    if downsample_box_size is not None:
        shape = (downsample_box_size, downsample_box_size)
    padding_factor = toolbox.dataset_preprocessor.padding_factor
    return (int(shape[0] * padding_factor), int(shape[1] * padding_factor))


def _count_class_populations(
    assignments: Int[Array, " n_images"], n_classes: int
) -> Int[Array, " n_classes"]:
    """Population of each class, with unassigned (-1) images counting toward none."""
    return jnp.bincount(
        jnp.where(assignments >= 0, assignments, n_classes), length=n_classes + 1
    )[:n_classes]


def _check_carry_shapes(carry: Class2DCarry, n_images: int) -> None:
    fields = (
        ("assignments", carry["assignments"], (n_images,)),
        ("angles", carry["angles"], (n_images,)),
        ("shifts", carry["shifts"], (n_images, 2)),
    )
    for name, value, shape in fields:
        if value.shape != shape:
            raise ValueError(
                f'`carry["{name}"]` has shape {value.shape}, expected {shape}. '
                f'All per-image fields must line up with `carry["data_indices"]`, '
                f"which holds {n_images} indices."
            )
