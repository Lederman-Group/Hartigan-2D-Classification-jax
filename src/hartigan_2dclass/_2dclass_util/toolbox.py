from typing import Any, Literal, TypedDict

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from cryojax.jax_util import NDArrayLike
from cryospax import RelionParticleDataset
from jaxtyping import Array, Float, PRNGKeyArray

from hartigan_2dclass.core import Class2DAverage, Class2DCarry, Class2DData
from hartigan_2dclass.operators import LowpassFilter

from ._assignments import (
    BatchHartiganClassAssignment,
    HartiganClassAssignment,
    LloydClassAssignment,
    OnlineLloydClassAssignment,
)
from ._averaging_tool import Class2DAveraging
from ._data_preprocessing import DatasetPreprocessor
from ._grid_search import (
    HartiganHierarchicalSE3Search,
    LloydHierarchicalSE3Search,
)
from ._loss import compute_kmeans_loss


DEFAULT_MASK_OPTIONS = dict(radius_fraction=0.5, rolloff_width=1.0)

DEFAULT_PREPROCESSING_OPTIONS = dict(
    window_dataset=True,
    window_inner_radius=0.85,
    window_outer_radius=0.95,
    padding_factor=2.0,
    constant_ctf=False,
)

DEFAULT_SE3_GRID_SEARCH_OPTIONS = dict(
    base_res=1,
    n_candidates=6,
    n_rounds=4,
    shift_search_range_in_A=0.5,
)
DEFAULT_COMPUTE_OPTIONS = dict(
    n_images_in_parallel=100,
    n_classes_in_parallel=5,
    n_angles_in_parallel=6,
)
ROTATION_OPTIONS = dict(
    order=0,
    mode="constant",
    cval=0.0,
)


class _AssignmentTool(TypedDict):
    online_lloyd: OnlineLloydClassAssignment
    batch_lloyd: LloydClassAssignment
    online_hartigan: HartiganClassAssignment
    batch_hartigan: BatchHartiganClassAssignment


class ComputeSettings(TypedDict):
    n_images_in_parallel: int
    n_classes_in_parallel: int
    n_angles_in_parallel: int


class RotationSettings(TypedDict):
    order: Literal[0, 1]
    mode: Literal["constant", "nearest", "wrap", "reflect", "mirror"]
    cval: float | complex


class Class2DToolbox(eqx.Module):
    n_classes: int
    assignment_tool: _AssignmentTool
    averaging_tool: Class2DAveraging
    # mask_settings: MaskSettings
    compute_settings: ComputeSettings
    dataset_preprocessor: DatasetPreprocessor
    rotation_options: dict[str, Any]

    def __init__(
        self,
        n_classes: int,
        mask_options: dict | None = None,
        se3_grid_search_options: dict | None = None,
        compute_options: dict | None = None,
        rotation_options: dict | None = None,
        preprocessing_options: dict | None = None,
    ):
        mask_options = _dict_to_options(mask_options, DEFAULT_MASK_OPTIONS)
        se3_grid_search_options = _dict_to_options(
            se3_grid_search_options, DEFAULT_SE3_GRID_SEARCH_OPTIONS
        )
        compute_options = _dict_to_options(compute_options, DEFAULT_COMPUTE_OPTIONS)
        rotation_options = _dict_to_options(rotation_options, ROTATION_OPTIONS)
        self.n_classes = n_classes
        # tools

        lloyd_grid_search = LloydHierarchicalSE3Search(**se3_grid_search_options)
        hartigan_grid_search = HartiganHierarchicalSE3Search(**se3_grid_search_options)
        self.assignment_tool = _AssignmentTool(
            batch_lloyd=LloydClassAssignment(
                n_classes=n_classes, grid_search=lloyd_grid_search
            ),
            batch_hartigan=BatchHartiganClassAssignment(
                n_classes=n_classes, grid_search=hartigan_grid_search
            ),
            online_lloyd=OnlineLloydClassAssignment(
                n_classes=n_classes, grid_search=lloyd_grid_search
            ),
            online_hartigan=HartiganClassAssignment(
                n_classes=n_classes, grid_search=hartigan_grid_search
            ),
        )
        self.averaging_tool = Class2DAveraging(n_classes=n_classes)

        preprocessing_options = _dict_to_options(
            preprocessing_options, DEFAULT_PREPROCESSING_OPTIONS
        )
        # print(preprocessing_options)
        self.dataset_preprocessor = DatasetPreprocessor(
            mask_radius_fraction=mask_options["radius_fraction"],
            mask_rolloff_width=mask_options["rolloff_width"],
            window_dataset=preprocessing_options["window_dataset"],
            window_inner_radius=preprocessing_options["window_inner_radius"],
            window_outer_radius=preprocessing_options["window_outer_radius"],
            padding_factor=preprocessing_options["padding_factor"],
        )

        self.compute_settings = ComputeSettings(
            n_images_in_parallel=compute_options["n_images_in_parallel"],
            n_classes_in_parallel=compute_options["n_classes_in_parallel"],
            n_angles_in_parallel=compute_options["n_angles_in_parallel"],
        )
        self.rotation_options = rotation_options

    def compute_whitening_filter(
        self,
        relion_dataset: RelionParticleDataset,
        *,
        n_images_in_parallel: int | None = None,
    ) -> Float[Array, "y_dim x_dim"]:
        return self.dataset_preprocessor.compute_whitening_filter(
            relion_dataset=relion_dataset,
            n_images_in_parallel=n_images_in_parallel
            if n_images_in_parallel is not None
            else self.compute_settings["n_images_in_parallel"],
        )

    def extract_data(
        self,
        relion_dataset: RelionParticleDataset,
        indices: NDArrayLike,
        downsample_box_size: int | None,
        whitening_filter: Float[Array, "y_dim x_dim"] | None = None,
        *,
        centers_particles: bool = False,
    ) -> Class2DData:
        return self.dataset_preprocessor.extract_data(
            relion_dataset=relion_dataset,
            indices=indices,
            downsample_box_size=downsample_box_size,
            whitening_filter=whitening_filter,
            n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
            centers_particles=centers_particles,
        )

    def initialize_classes(
        self,
        key: PRNGKeyArray,
        data: Class2DData,
        frequency_cutoff_in_A: float = 1 / 60.0,
        data_indices: NDArrayLike | None = None,
    ) -> Class2DCarry:
        """Build a starting carry by assigning images to classes at random.

        `data_indices` are the indices of `data`'s images in the underlying
        `RelionParticleDataset`; pass the same array given to `extract_data`.
        Defaults to `arange(n_images)`, which is only correct when `data` was
        extracted for the whole dataset in order.
        """
        frequency_grid = data["image_config"].get_frequency_grid(
            physical=True, full=False
        )
        lp_filter = LowpassFilter(
            frequency_grid,
            frequency_cutoff=frequency_cutoff_in_A,  # resolution cutoff
            rolloff_width_fraction=0.1,
        )

        n_images = data["images_fft"].shape[0]
        if data_indices is None:
            data_indices = jnp.arange(n_images, dtype=jnp.int32)
        else:
            data_indices = jnp.asarray(data_indices, dtype=jnp.int32)
            if data_indices.shape != (n_images,):
                raise ValueError(
                    f"`data_indices` has shape {data_indices.shape}, but `data` holds "
                    f"{n_images} images. They must be in one-to-one correspondence."
                )

        rand_indices = jr.permutation(key, n_images)
        random_assignments = jnp.arange(n_images) % self.n_classes
        random_assignments = random_assignments[rand_indices]
        zero_angles = jnp.zeros((n_images,), dtype=float)
        zero_shifts = jnp.zeros((n_images, 2), dtype=float)
        class_popuations = jnp.bincount(random_assignments, length=self.n_classes)

        carry = self.average(
            data=data,
            carry=Class2DCarry(
                class_averages=Class2DAverage(
                    lhs=jnp.zeros(
                        (self.n_classes, *data["images_fft"].shape[1:]), dtype=complex
                    ),
                    rhs=jnp.zeros(
                        (self.n_classes, *data["images_fft"].shape[1:]), dtype=complex
                    ),
                ),
                data_indices=data_indices,
                angles=zero_angles,
                shifts=zero_shifts,
                assignments=random_assignments,
                class_populations=class_popuations,
            ),
            centers_rhs=True,
        )

        class_averages = carry["class_averages"]
        class_averages = eqx.tree_at(
            where=lambda x: x.rhs,
            pytree=class_averages,
            replace_fn=lambda rhs: lp_filter.get()[None, ...] * rhs,
        )
        carry["class_averages"] = class_averages
        return carry

    def assign(
        self,
        data: Class2DData,
        carry: Class2DCarry,
        method: Literal["on-lloyd", "on-hartigan", "b-hartigan", "b-lloyd"],
        *,
        key: PRNGKeyArray | None = None,
        uncertainty: float = 0.0,
        image_range: tuple[int, int] | None = None,
        chunk_size: int | None = None,
    ) -> Class2DCarry:
        """Assign images to classes with `method`.

        `image_range` restricts the sweep to rows `[start, stop)` of `data`,
        leaving the rest of the pool assigned as-is. `chunk_size` makes
        `b-hartigan` assign that range in chunks, re-averaging after each one
        (`chunk_size=1` is online Hartigan, `None` is a single unstable batch --
        see `_compute_batch_hartigan_assignments`). Both are only meaningful for
        the Hartigan methods.
        """
        if image_range is not None and method not in ("on-hartigan", "b-hartigan"):
            raise ValueError(
                "`image_range` is only supported by 'on-hartigan' and 'b-hartigan', "
                f"not {method!r}."
            )
        if chunk_size is not None and method != "b-hartigan":
            raise ValueError(
                f"`chunk_size` is only supported by 'b-hartigan', not {method!r}."
            )
        if method == "b-lloyd":
            carry = self.assignment_tool["batch_lloyd"](
                data=data,
                carry=carry,
                rotation_options=self.rotation_options,
                key=key,
                uncertainty=uncertainty,
                n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
                n_classes_in_parallel=self.compute_settings["n_classes_in_parallel"],
                n_angles_in_parallel=self.compute_settings["n_angles_in_parallel"],
            )
        elif method == "b-hartigan":
            carry = self.assignment_tool["batch_hartigan"](
                data=data,
                carry=carry,
                rotation_options=self.rotation_options,
                averaging_tool=self.averaging_tool,
                key=key,
                uncertainty=uncertainty,
                n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
                n_classes_in_parallel=self.compute_settings["n_classes_in_parallel"],
                n_angles_in_parallel=self.compute_settings["n_angles_in_parallel"],
                chunk_size=chunk_size,
                image_range=image_range,
            )
        elif method == "on-lloyd":
            carry = self.assignment_tool["online_lloyd"](
                data=data,
                carry=carry,
                rotation_options=self.rotation_options,
                key=key,
                uncertainty=uncertainty,
                n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
                n_classes_in_parallel=self.compute_settings["n_classes_in_parallel"],
                n_angles_in_parallel=self.compute_settings["n_angles_in_parallel"],
                averaging_tool=self.averaging_tool,
            )
        elif method == "on-hartigan":
            carry = self.assignment_tool["online_hartigan"](
                data=data,
                carry=carry,
                rotation_options=self.rotation_options,
                key=key,
                uncertainty=uncertainty,
                n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
                n_classes_in_parallel=self.compute_settings["n_classes_in_parallel"],
                n_angles_in_parallel=self.compute_settings["n_angles_in_parallel"],
                averaging_tool=self.averaging_tool,
                image_range=image_range,
            )

        else:
            raise ValueError(
                f"Invalid assignment method: {method}. Must be 'lloyd' or 'hartigan'."
            )
        return carry

    def average(
        self, data: Class2DData, carry: Class2DCarry, *, centers_rhs: bool = False
    ) -> Class2DCarry:
        return self.averaging_tool(
            data=data,
            carry=carry,
            rotation_options=self.rotation_options,
            centers_rhs=centers_rhs,
            n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
        )

    def compute_kmeans_loss(
        self,
        data: Class2DData,
        carry: Class2DCarry,
    ) -> Float[Array, ""]:
        """Compute the k-means loss for the current assignments.

        This is the sum of squared distances between each image and its assigned
        class average.
        """
        return compute_kmeans_loss(
            data=data,
            carry=carry,
            rotation_options=self.rotation_options,
            n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
        )


def _dict_to_options(d: dict | None, default_options: dict) -> dict:
    options = default_options.copy()
    if d is not None:
        options.update(d)
    return options
