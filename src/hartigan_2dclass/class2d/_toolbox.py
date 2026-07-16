from typing import Any, Literal, TypedDict

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from cryojax.jax_util import filter_bmap, make_filter_spec, NDArrayLike
from cryojax.simulator import BasicImageConfig
from cryospax import RelionParticleDataset
from jaxtyping import Array, Complex, Float, Int, PRNGKeyArray

from hartigan_2dclass.grid_search import (
    FourierSpaceHierarchicaSE3CorrSearch,
    FourierSpaceHierarchicaSE3NoShiftSearch,
)
from hartigan_2dclass.operators import LowpassFilter, PhaseShiftFFT, RotateFFT

from ._assignments import HartiganClassAssignment, LloydClassAssignment
from ._averaging import Class2DAverage, Class2DAveraging
from ._preprocessing import DatasetPreprocessor
from ._utility_classes import Class2DCarry, Class2DData
from ._utils import convert_class_averages_to_array


DEFAULT_MASK_OPTIONS = dict(radius_fraction=0.5, rolloff_width=1.0)

DEFAULT_PREPROCESSING_OPTIONS = dict(
    window_dataset=True,
    window_inner_radius=0.85,
    window_outer_radius=0.95,
    padding_factor=2.0,
    centers_particles=False,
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
    n_shifts_in_parallel=4,
)
ROTATION_OPTIONS = dict(
    order=1,
    mode="wrap",
    cval=0.0,
)

DATA_VMAP_AXES = dict(
    images_fft=0,
    ctfs=0,
    image_config=None,
    mask=None,
)

CARRY_DATA_VMAP_AXES = dict(
    angles=0,
    shifts=0,
    class_averages=None,
    assignments=0,
)

CARRY_CLASS_VMAP_AXES = dict(
    angles=0,
    shifts=0,
    class_averages=0,
    assignments=None,
)


def where_vmap_carry_class(carry: Class2DCarry):
    return (carry["angles"], carry["shifts"], carry["class_averages"])


def where_vmap_carry_data(carry: Class2DCarry):
    return (carry["assignments"], carry["angles"], carry["shifts"])


def where_vmap_data(data: Class2DData):
    return (
        data["images_fft"],
        data["ctfs"],
    )


class _AssignmentTool(TypedDict):
    lloyd: LloydClassAssignment
    hartigan: HartiganClassAssignment


class ComputeSettings(TypedDict):
    n_images_in_parallel: int
    n_classes_in_parallel: int
    n_angles_in_parallel: int
    n_shifts_in_parallel: int


class RotationSettings(TypedDict):
    order: Literal[0, 1]
    mode: Literal["constant", "nearest", "wrap", "reflect", "mirror"]
    cval: float | complex


# class MaskSettings(TypedDict):
#     radius_fraction: float
#     rolloff_width: float


class Class2DToolbox(eqx.Module):
    n_classes: int
    estimates_shifts: bool
    se3_grid_search: (
        FourierSpaceHierarchicaSE3CorrSearch | FourierSpaceHierarchicaSE3NoShiftSearch
    )
    assignment_tool: _AssignmentTool
    averaging_tool: Class2DAveraging
    # mask_settings: MaskSettings
    compute_settings: ComputeSettings
    dataset_preprocessor: DatasetPreprocessor
    rotation_options: dict[str, Any]

    def __init__(
        self,
        n_classes: int,
        estimates_shifts: bool = True,
        mask_options: dict | None = None,
        se3_grid_search_options: dict | None = None,
        compute_options: dict | None = None,
        rotation_options: dict | None = None,
        preprocessing_options: dict | None = None,
    ):
        self.estimates_shifts = estimates_shifts
        mask_options = _dict_to_options(mask_options, DEFAULT_MASK_OPTIONS)
        se3_grid_search_options = _dict_to_options(
            se3_grid_search_options, DEFAULT_SE3_GRID_SEARCH_OPTIONS
        )
        compute_options = _dict_to_options(compute_options, DEFAULT_COMPUTE_OPTIONS)
        rotation_options = _dict_to_options(rotation_options, ROTATION_OPTIONS)
        self.n_classes = n_classes
        # tools
        self.assignment_tool = _AssignmentTool(
            lloyd=LloydClassAssignment(n_classes=n_classes),
            hartigan=HartiganClassAssignment(n_classes=n_classes),
        )
        self.averaging_tool = Class2DAveraging(n_classes=n_classes)
        if estimates_shifts:
            self.se3_grid_search = FourierSpaceHierarchicaSE3CorrSearch(
                **se3_grid_search_options
            )
        else:
            se3_grid_search_options.pop("shift_search_range_in_A", None)
            self.se3_grid_search = FourierSpaceHierarchicaSE3NoShiftSearch(
                **se3_grid_search_options
            )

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
            centers_particles=preprocessing_options["centers_particles"],
        )

        # settings

        # self.mask_settings = MaskSettings(
        #     radius_fraction=mask_options["radius_fraction"],
        #     rolloff_width=mask_options["rolloff_width"],
        # )
        self.compute_settings = ComputeSettings(
            n_images_in_parallel=compute_options["n_images_in_parallel"],
            n_classes_in_parallel=compute_options["n_classes_in_parallel"],
            n_angles_in_parallel=compute_options["n_angles_in_parallel"],
            n_shifts_in_parallel=compute_options["n_shifts_in_parallel"],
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
    ) -> Class2DData:
        return self.dataset_preprocessor.extract_data(
            relion_dataset=relion_dataset,
            indices=indices,
            downsample_box_size=downsample_box_size,
            whitening_filter=whitening_filter,
            n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
        )

    def initialize_classes(
        self,
        key: PRNGKeyArray,
        data: Class2DData,
        frequency_cutoff_in_A: float = 1 / 60.0,
    ) -> tuple[Class2DCarry, LowpassFilter]:
        frequency_grid = data["image_config"].get_frequency_grid(physical=True, full=True)
        lp_filter = LowpassFilter(
            frequency_grid,
            frequency_cutoff=frequency_cutoff_in_A,  # resolution cutoff
            rolloff_width_fraction=0.1,
        )

        n_images = data["images_fft"].shape[0]
        rand_indices = jr.permutation(key, n_images)
        random_assignments = jnp.arange(n_images) % self.n_classes
        random_assignments = random_assignments[rand_indices]
        zero_angles = jnp.zeros((n_images, self.n_classes), dtype=float)
        zero_shifts = jnp.zeros((n_images, self.n_classes, 2), dtype=float)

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
                angles=zero_angles,
                shifts=zero_shifts,
                assignments=random_assignments,
            ),
            centers_rhs=True,
        )
        return carry, lp_filter

    def assign(
        self,
        data: Class2DData,
        carry: Class2DCarry,
        method: Literal["lloyd", "hartigan", "mb-hartigan", "mb-lloyd"],
        *,
        key: PRNGKeyArray | None = None,
        uncertainty: float = 0.0,
        # mb_subset_size: int | None = None,
        subset_indices: NDArrayLike | None = None,
    ) -> Class2DCarry:
        if method == "lloyd":
            assignments = self.assignment_tool["lloyd"](
                data=data,
                carry=carry,
                rotation_options=self.rotation_options,
                key=key,
                uncertainty=uncertainty,
                n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
                n_classes_in_parallel=self.compute_settings["n_classes_in_parallel"],
            )
        elif method == "hartigan":
            assignments = self.assignment_tool["hartigan"](
                data=data,
                carry=carry,
                rotation_options=self.rotation_options,
                key=key,
                uncertainty=uncertainty,
                n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
                n_classes_in_parallel=self.compute_settings["n_classes_in_parallel"],
            )

        elif method == "mb-hartigan":
            # assert mb_subset_size is not None, (
            #     "Subset size must be provided for mini-batch Hartigan."
            # )

            # assert key is not None, "PRNG key must be provided for mini-batch Hartigan."
            assert (
                subset_indices is not None
            ), "Subset indices must be provided for mini-batch Hartigan."

            # key_temp, key_subset = jr.split(key)
            # subset_indices = jr.choice(
            #     key_subset,
            #     data["images_fft"].shape[0],
            #     (mb_subset_size,),
            #     replace=False,
            # )

            tmp_assignments = self.assignment_tool["hartigan"](
                data=Class2DData(
                    images_fft=data["images_fft"][subset_indices],
                    ctfs=data["ctfs"][subset_indices],
                    image_config=data["image_config"],
                    mask=data["mask"],
                ),
                carry=Class2DCarry(
                    class_averages=carry["class_averages"],
                    angles=carry["angles"][subset_indices],
                    shifts=carry["shifts"][subset_indices],
                    assignments=carry["assignments"][subset_indices],
                ),
                rotation_options=self.rotation_options,
                key=None,  # key_temp,
                uncertainty=0.0,  # uncertainty,
                n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
                n_classes_in_parallel=self.compute_settings["n_classes_in_parallel"],
            )
            assignments = carry["assignments"].at[subset_indices].set(tmp_assignments)
        elif method == "mb-lloyd":
            # assert mb_subset_size is not None, (
            #     "Subset size must be provided for mini-batch Hartigan."
            # )

            # assert key is not None, "PRNG key must be provided for mini-batch Hartigan."
            assert (
                subset_indices is not None
            ), "Subset indices must be provided for mini-batch Lloyd."

            # key_temp, key_subset = jr.split(key)
            # subset_indices = jr.choice(
            #     key_subset,
            #     data["images_fft"].shape[0],
            #     (mb_subset_size,),
            #     replace=False,
            # )

            tmp_assignments = self.assignment_tool["lloyd"](
                data=Class2DData(
                    images_fft=data["images_fft"][subset_indices],
                    ctfs=data["ctfs"][subset_indices],
                    image_config=data["image_config"],
                    mask=data["mask"],
                ),
                carry=Class2DCarry(
                    class_averages=carry["class_averages"],
                    angles=carry["angles"][subset_indices],
                    shifts=carry["shifts"][subset_indices],
                    assignments=carry["assignments"][subset_indices],
                ),
                rotation_options=self.rotation_options,
                key=None,  # key_temp,
                uncertainty=0.0,  # uncertainty,
                n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
                n_classes_in_parallel=self.compute_settings["n_classes_in_parallel"],
            )
            assignments = carry["assignments"].at[subset_indices].set(tmp_assignments)
        else:
            raise ValueError(
                f"Invalid assignment method: {method}. Must be 'lloyd' or 'hartigan'."
            )
        carry["assignments"] = assignments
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

    def search_angles_and_shifts(
        self,
        data: Class2DData,
        carry: Class2DCarry,
        *,
        subset_indices: NDArrayLike | None = None,
        removes_sample_influence: bool = False,
    ) -> Class2DCarry:
        # jax.debug.print("Reach layer 0")

        if subset_indices is not None:
            angles, shifts = search_angles_and_shifts_all_images_all_classes(
                data=Class2DData(
                    images_fft=data["images_fft"][subset_indices],
                    ctfs=data["ctfs"][subset_indices],
                    image_config=data["image_config"],
                    mask=data["mask"],
                ),
                carry=Class2DCarry(
                    class_averages=carry["class_averages"],
                    angles=carry["angles"][subset_indices],
                    shifts=carry["shifts"][subset_indices],
                    assignments=carry["assignments"][subset_indices],
                ),
                se3_grid_search=self.se3_grid_search,
                rotation_options=self.rotation_options,
                compute_settings=self.compute_settings,
                removes_sample_influence=removes_sample_influence,
            )

            carry["angles"] = carry["angles"].at[subset_indices].set(angles)
            carry["shifts"] = carry["shifts"].at[subset_indices].set(shifts)
        else:
            angles, shifts = search_angles_and_shifts_all_images_all_classes(
                data=data,
                carry=carry,
                se3_grid_search=self.se3_grid_search,
                rotation_options=self.rotation_options,
                compute_settings=self.compute_settings,
                removes_sample_influence=removes_sample_influence,
            )

            carry["angles"] = angles
            carry["shifts"] = shifts
        return carry

    def align_to_assigned_classes(
        self, data: Class2DData, carry: Class2DCarry
    ) -> Class2DCarry:
        angles, shifts = search_angles_and_shifts_all_images_assigned_class(
            data=data,
            carry=carry,
            se3_grid_search=self.se3_grid_search,
            rotation_options=self.rotation_options,
            compute_settings=self.compute_settings,
        )
        # print(angles, shifts)
        carry["angles"] = (
            carry["angles"]
            .at[jnp.arange(data["images_fft"].shape[0]), carry["assignments"]]
            .set(angles)
        )
        carry["shifts"] = (
            carry["shifts"]
            .at[jnp.arange(data["images_fft"].shape[0]), carry["assignments"]]
            .set(shifts)
        )
        return carry


def _dict_to_options(d: dict | None, default_options: dict) -> dict:
    options = default_options.copy()
    if d is not None:
        options.update(d)
    return options


def _remove_sample_from_class_average(
    class_average: Class2DAverage,
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    image_config: BasicImageConfig,
    rotation_options: dict[str, Any],
) -> Class2DAverage:
    frequency_grid = image_config.get_frequency_grid(physical=False, full=True)
    rotation_op = RotateFFT(
        angle, frequency_grid, dtype=image_fft.dtype, **rotation_options
    )
    shift_op = PhaseShiftFFT(shift, frequency_grid / image_config.pixel_size)

    adj_ctf2 = rotation_op.adj_mv((jnp.abs(ctf) ** 2).astype(image_fft.dtype)).real

    return Class2DAverage(
        lhs=class_average.lhs - adj_ctf2,
        rhs=class_average.rhs - rotation_op.adj_mv(shift_op.adj_mv(ctf * image_fft)),
    )


@eqx.filter_vmap(in_axes=(None, CARRY_CLASS_VMAP_AXES, 0, None, None, None, None))
def _search_angles_and_shifts(
    data: Class2DData,
    carry: Class2DCarry,
    class_idx: Int[Array, ""],
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
    rotation_options: dict[str, Any],
    compute_settings: ComputeSettings,
    removes_sample_influence: bool,
) -> tuple[Float[Array, " n_classes"], Float[Array, "n_classes 2"]]:
    # jax.debug.print("Reach: layer 3")

    class_average_tmp = jax.lax.cond(
        jnp.logical_and(carry["assignments"] == class_idx, removes_sample_influence),
        lambda x: _remove_sample_from_class_average(
            x,
            data["images_fft"],
            data["ctfs"],
            carry["angles"],
            carry["shifts"],
            data["image_config"],
            rotation_options,
        ),
        lambda x: x,
        operand=carry["class_averages"],
    )
    class_average_as_array = convert_class_averages_to_array(
        class_average_tmp, mask=data["mask"], lp_filter=None
    )
    # jax.debug.print("Class Avg Shape: {s}", s=class_average_as_array.shape)
    angles, shifts = se3_grid_search.search(
        data["images_fft"],
        ctf=data["ctfs"],
        class_average=class_average_as_array,
        image_config=data["image_config"],
        rotation_options=rotation_options,
        mask=data["mask"],
        n_angles_in_parallel=compute_settings["n_angles_in_parallel"],
        n_shifts_in_parallel=compute_settings["n_shifts_in_parallel"],
    )
    return angles, shifts


@eqx.filter_vmap(in_axes=(DATA_VMAP_AXES, CARRY_DATA_VMAP_AXES, None, None, None, None))
def _search_angles_and_shifts_all_classes(
    data: Class2DData,
    carry: Class2DCarry,
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
    rotation_options: dict[str, Any],
    compute_settings: ComputeSettings,
    removes_sample_influence: bool,
) -> tuple[Float[Array, "n_classes n_classes"], Float[Array, "n_classes n_classes 2"]]:
    # jax.debug.print("Reach: layer 2")
    carry_data_filter_spec = make_filter_spec(carry, where=where_vmap_carry_class)
    carry_vmap, carry_novmap = eqx.partition(carry, carry_data_filter_spec)
    return filter_bmap(
        lambda x: _search_angles_and_shifts(
            data,
            eqx.combine(x[0], carry_novmap),
            x[1],
            se3_grid_search,
            rotation_options,
            compute_settings,
            removes_sample_influence,
        ),
        xs=(carry_vmap, jnp.arange(carry["class_averages"].lhs.shape[0])),
        batch_size=compute_settings["n_classes_in_parallel"],
    )


@eqx.filter_jit
def search_angles_and_shifts_all_images_all_classes(
    data: Class2DData,
    carry: Class2DCarry,
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
    rotation_options: dict[str, Any],
    compute_settings: ComputeSettings,
    removes_sample_influence: bool,
) -> tuple[Float[Array, "n_images n_classes"], Float[Array, "n_images n_classes 2"]]:
    # jax.debug.print("Reach: layer 1")
    data_filter_spec = make_filter_spec(data, where=where_vmap_data)
    data_vmap, data_novmap = eqx.partition(data, data_filter_spec)

    carry_data_filter_spec = make_filter_spec(carry, where=where_vmap_carry_data)
    carry_vmap, carry_novmap = eqx.partition(carry, carry_data_filter_spec)
    return filter_bmap(
        lambda x: _search_angles_and_shifts_all_classes(
            eqx.combine(x[0], data_novmap),
            eqx.combine(x[1], carry_novmap),
            se3_grid_search,
            rotation_options,
            compute_settings,
            removes_sample_influence,
        ),
        xs=(data_vmap, carry_vmap),
        batch_size=compute_settings["n_images_in_parallel"],
    )


@eqx.filter_vmap(in_axes=(DATA_VMAP_AXES, CARRY_DATA_VMAP_AXES, None, None, None))
def _search_angles_and_shifts_to_aligned_class(
    data: Class2DData,
    carry: Class2DCarry,
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
    rotation_options: dict[str, Any],
    compute_settings: ComputeSettings,
) -> tuple[Float[Array, " n_classes"], Float[Array, "n_classes 2"]]:
    # jax.debug.print("Reach: layer 3")

    class_idx = carry["assignments"]

    class_average_tmp = Class2DAverage(
        lhs=carry["class_averages"].lhs[class_idx],
        rhs=carry["class_averages"].rhs[class_idx],
    )
    class_average_as_array = convert_class_averages_to_array(
        class_average_tmp, mask=data["mask"], lp_filter=None
    )
    # jax.debug.print("Class Avg Shape: {s}", s=class_average_as_array.shape)
    angles, shifts = se3_grid_search.search(
        data["images_fft"],
        ctf=data["ctfs"],
        class_average=class_average_as_array,
        image_config=data["image_config"],
        rotation_options=rotation_options,
        mask=data["mask"],
        n_angles_in_parallel=compute_settings["n_angles_in_parallel"],
        n_shifts_in_parallel=compute_settings["n_shifts_in_parallel"],
    )

    # jax.debug.print(
    #     "Assignment: {s}, Angles: {a}, Shifts: {sh}", s=class_idx, a=angles, sh=shifts
    # )
    return angles, shifts


@eqx.filter_jit
def search_angles_and_shifts_all_images_assigned_class(
    data: Class2DData,
    carry: Class2DCarry,
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
    rotation_options: dict[str, Any],
    compute_settings: ComputeSettings,
) -> tuple[Float[Array, "n_images n_classes"], Float[Array, "n_images n_classes 2"]]:
    # jax.debug.print("Reach: layer 1")
    data_filter_spec = make_filter_spec(data, where=where_vmap_data)
    data_vmap, data_novmap = eqx.partition(data, data_filter_spec)

    carry_data_filter_spec = make_filter_spec(carry, where=where_vmap_carry_data)
    carry_vmap, carry_novmap = eqx.partition(carry, carry_data_filter_spec)
    return filter_bmap(
        lambda x: _search_angles_and_shifts_to_aligned_class(
            eqx.combine(x[0], data_novmap),
            eqx.combine(x[1], carry_novmap),
            se3_grid_search,
            rotation_options,
            compute_settings,
        ),
        xs=(data_vmap, carry_vmap),
        batch_size=compute_settings["n_images_in_parallel"],
    )
