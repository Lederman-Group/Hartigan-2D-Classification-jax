from typing import Literal, TypedDict

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from cryojax.jax_util import filter_bmap, NDArrayLike
from cryojax.simulator import BasicImageConfig
from cryospax import RelionParticleDataset
from jaxtyping import Array, Complex, Float, PRNGKeyArray

from hartigan_2dclass.grid_search import FourierSpaceHierarchicaSE3CorrSearch
from hartigan_2dclass.operators import (
    LowpassFilter,
)

from ._assignments import HartiganClassAssignment, LloydClassAssignment
from ._averaging import Class2DAverage, Class2DAveraging
from ._preprocessing import DatasetPreprocessor
from ._utility_classes import Class2DCarry, Class2DData
from ._utils import convert_class_averages_to_array


DEFAULT_MASK_OPTIONS = dict(radius_fraction=0.5, rolloff_width=1.0)

DEFAULT_SE3_GRID_SEARCH_OPTIONS = dict(
    base_res=1,
    n_candidates=6,
    n_rounds=4,
    shift_search_width_fraction=0.5,
)
DEFAULT_COMPUTE_OPTIONS = dict(
    n_images_in_parallel=100,
    n_classes_in_parallel=5,
    n_angles_in_parallel=6,
    n_shifts_in_parallel=4,
)


class _AssignmentTool(TypedDict):
    lloyd: LloydClassAssignment | None
    hartigan: HartiganClassAssignment | None


class ComputeSettings(TypedDict):
    n_images_in_parallel: int
    n_classes_in_parallel: int
    n_angles_in_parallel: int
    n_shifts_in_parallel: int


# class MaskSettings(TypedDict):
#     radius_fraction: float
#     rolloff_width: float


class Class2DToolbox(eqx.Module):
    n_classes: int
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch
    assignment_tool: _AssignmentTool
    averaging_tool: Class2DAveraging
    # mask_settings: MaskSettings
    compute_settings: ComputeSettings
    dataset_preprocessor: DatasetPreprocessor

    def __init__(
        self,
        n_classes: int,
        mask_options: dict | None = None,
        se3_grid_search_options: dict | None = None,
        compute_options: dict | None = None,
    ):
        mask_options = _dict_to_options(mask_options, DEFAULT_MASK_OPTIONS)
        se3_grid_search_options = _dict_to_options(
            se3_grid_search_options, DEFAULT_SE3_GRID_SEARCH_OPTIONS
        )
        compute_options = _dict_to_options(compute_options, DEFAULT_COMPUTE_OPTIONS)

        self.n_classes = n_classes
        # tools
        self.assignment_tool = _AssignmentTool(
            lloyd=LloydClassAssignment(n_classes=n_classes),
            hartigan=HartiganClassAssignment(n_classes=n_classes),
        )
        self.averaging_tool = Class2DAveraging(n_classes=n_classes)
        self.se3_grid_search = FourierSpaceHierarchicaSE3CorrSearch(
            **se3_grid_search_options
        )
        self.dataset_preprocessor = DatasetPreprocessor(
            mask_radius_fraction=mask_options["radius_fraction"],
            mask_rolloff_width=mask_options["rolloff_width"],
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

    def extract_data(
        self,
        relion_dataset: RelionParticleDataset,
        indices: NDArrayLike,
        downsample_box_size: int | None,
    ) -> Class2DData:
        return self.dataset_preprocessor(
            relion_dataset=relion_dataset,
            indices=indices,
            downsample_box_size=downsample_box_size,
            n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
        )

    def initialize_classes(
        self,
        key: PRNGKeyArray,
        data: Class2DData,
    ) -> tuple[Class2DCarry, LowpassFilter]:
        frequency_grid = data.image_config.get_frequency_grid(physical=True, full=True)
        lp_filter = LowpassFilter(
            frequency_grid,
            frequency_cutoff=1 / 60,  # 60A resolution cutoff
            grid_spacing=data.image_config.pixel_size,
        )

        n_images = data.images_fft.shape[0]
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
                        (self.n_classes, *data.images_fft.shape[1:]), dtype=complex
                    ),
                    rhs=jnp.zeros(
                        (self.n_classes, *data.images_fft.shape[1:]), dtype=complex
                    ),
                ),
                angles=zero_angles,
                shifts=zero_shifts,
                assignments=random_assignments,
            ),
        )
        return carry, lp_filter

    def assign(
        self,
        data: Class2DData,
        carry: Class2DCarry,
        method: Literal["lloyd", "hartigan", "mb-hartigan"],
        *,
        key: PRNGKeyArray | None = None,
        uncertainty: float = 0.0,
        mb_subset_size: int | None = None,
    ) -> Class2DCarry:
        if method == "lloyd":
            assert (
                self.assignment_tool["lloyd"] is not None
            ), "Lloyd assignment tool is not initialized."
            assignments = self.assignment_tool["lloyd"](
                data=data,
                carry=carry,
                key=key,
                uncertainty=uncertainty,
                n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
                n_classes_in_parallel=self.compute_settings["n_classes_in_parallel"],
            )
        elif method == "hartigan":
            assert (
                self.assignment_tool["hartigan"] is not None
            ), "Hartigan assignment tool is not initialized."

            assignments = self.assignment_tool["hartigan"](
                data=data,
                carry=carry,
                key=key,
                uncertainty=uncertainty,
                n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
                n_classes_in_parallel=self.compute_settings["n_classes_in_parallel"],
            )

        elif method == "mb-hartigan":
            assert (
                self.assignment_tool["hartigan"] is not None
            ), "Hartigan assignment tool is not initialized."
            assert (
                mb_subset_size is not None
            ), "Subset size must be provided for mini-batch Hartigan."
            assert key is not None, "PRNG key must be provided for mini-batch Hartigan."

            key_temp, key_subset = jr.split(key)
            random_subset_idx = jr.choice(
                key_subset,
                data.images_fft.shape[0],
                (mb_subset_size,),
                replace=False,
            )

            tmp_assignments = self.assignment_tool["hartigan"](
                data=Class2DData(
                    images_fft=data.images_fft[random_subset_idx],
                    ctfs=data.ctfs[random_subset_idx],
                    image_config=data.image_config,
                    mask=data.mask,
                ),
                carry=Class2DCarry(
                    class_averages=carry.class_averages,
                    angles=carry.angles[random_subset_idx],
                    shifts=carry.shifts[random_subset_idx],
                    assignments=carry.assignments[random_subset_idx],
                ),
                key=key_temp,
                uncertainty=uncertainty,
                n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
                n_classes_in_parallel=self.compute_settings["n_classes_in_parallel"],
            )
            assignments = carry.assignments.at[random_subset_idx].set(tmp_assignments)
        else:
            raise ValueError(
                f"Invalid assignment method: {method}. Must be 'lloyd' or 'hartigan'."
            )
        return eqx.tree_at(lambda c: c.assignments, carry, assignments)

    def average(
        self, data: Class2DData, carry: Class2DCarry, *, centers_rhs: bool = False
    ) -> Class2DCarry:
        return self.averaging_tool(
            data=data,
            carry=carry,
            centers_rhs=centers_rhs,
            n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
        )

    def search_angles_and_shifts(
        self,
        data: Class2DData,
        carry: Class2DCarry,
        *,
        removes_sample_influence: bool = False,
    ) -> Class2DCarry:
        if removes_sample_influence:
            raise NotImplementedError(
                "Removing sample influence in angle and shift search "
                "is not implemented yet."
            )

        class_averages_as_array = convert_class_averages_to_array(
            carry.class_averages, mask=data.mask
        )
        angles, shifts = search_angles_and_shifts_all_images(
            images_fft=data.images_fft,
            ctfs=data.ctfs,
            class_averages_as_array=class_averages_as_array,
            image_config=data.image_config,
            se3_grid_search=self.se3_grid_search,
            n_images_in_parallel=self.compute_settings["n_images_in_parallel"],
            n_classes_in_parallel=self.compute_settings["n_classes_in_parallel"],
            n_angles_in_parallel=self.compute_settings["n_angles_in_parallel"],
            n_shifts_in_parallel=self.compute_settings["n_shifts_in_parallel"],
        )
        return eqx.tree_at(
            lambda c: (c.angles, c.shifts),
            carry,
            (angles, shifts),
        )


def _dict_to_options(d: dict | None, default_options: dict) -> dict:
    options = default_options.copy()
    if d is not None:
        options.update(d)
    return options


@eqx.filter_vmap(in_axes=(None, None, 0, None, None, None, None))
def _search_angles_and_shifts(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    class_average: Complex[Array, "y_dim x_dim"],
    image_config: BasicImageConfig,
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
    n_angles_in_parallel: int,
    n_shifts_in_parallel: int,
) -> tuple[Float[Array, " n_classes"], Float[Array, "n_classes 2"]]:
    angles, shifts = se3_grid_search.search(
        image_fft,
        ctf=ctf,
        class_average=class_average,
        image_config=image_config,
        n_angles_in_parallel=n_angles_in_parallel,
        n_shifts_in_parallel=n_shifts_in_parallel,
    )
    return angles, shifts


@eqx.filter_vmap(in_axes=(0, 0, None, None, None, None, None, None))
def _search_angles_and_shifts_all_classes(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    class_avgs: Complex[Array, "n_classes y_dim x_dim"],
    image_config: BasicImageConfig,
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
    n_shifts_in_parallel: int,
) -> tuple[Float[Array, "n_classes n_classes"], Float[Array, "n_classes n_classes 2"]]:
    return filter_bmap(
        lambda x: _search_angles_and_shifts(
            image_fft,
            ctf,
            x,
            image_config,
            se3_grid_search,
            n_angles_in_parallel,
            n_shifts_in_parallel,
        ),
        xs=class_avgs,
        batch_size=n_classes_in_parallel,
    )


@eqx.filter_jit
def search_angles_and_shifts_all_images(
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    class_averages_as_array: Complex[Array, "n_classes y_dim x_dim"],
    image_config: BasicImageConfig,
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
    n_images_in_parallel: int,
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
    n_shifts_in_parallel: int,
) -> tuple[Float[Array, "n_images n_classes"], Float[Array, "n_images n_classes 2"]]:
    return filter_bmap(
        lambda x: _search_angles_and_shifts_all_classes(
            x[0],
            x[1],
            class_averages_as_array,
            image_config,
            se3_grid_search,
            n_classes_in_parallel,
            n_angles_in_parallel,
            n_shifts_in_parallel,
        ),
        xs=(images_fft, ctfs),
        batch_size=n_images_in_parallel,
    )
