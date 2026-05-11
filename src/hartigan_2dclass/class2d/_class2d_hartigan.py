import os
import pathlib
import shutil

import cryojax.ndimage as cxim
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from cryojax.simulator import BasicImageConfig
from cryospax import RelionParticleDataset
from jaxtyping import Array, Complex, Float, PRNGKeyArray
from tqdm import tqdm

from hartigan_2dclass.grid_search import FourierSpaceHierarchicaSE3CorrSearch
from hartigan_2dclass.operators import FourierMask

from ._assignments import HartiganClassAssignment, LloydClassAssignment
from ._averaging import Class2DAveraging
from ._base_classes import Abstract2DClass, Class2DSolution
from ._common_functions import (
    compute_class_averages,
    compute_ctf,
    compute_final_classes,
    downsample_images,
    search_angles_and_shifts_all_images,
)
from ._diagnostic_utils import _plot_class_averages
from ._init_strategies import initialize_classes


# @eqx.filter_jit
# @eqx.filter_vmap(in_axes=(0, 0, 0, 0, None, None, None, None))
# @eqx.filter_vmap(in_axes=(None, None, None, 0, 0, 0, None, None))
# def vmaped_angle_search_with_ctf_hart(
#     image: Complex[Array, " y_dim x_dim"],
#     ctf: Float[Array, " y_dim x_dim"],
#     assignment: Int[Array, ""],
#     angle: Float[Array, ""],
#     class_average: Class2DAveraging,
#     class_idx: Int[Array, ""],
#     se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
#     mask_operator: FourierMask,
# ) -> Float[Array, ""]:
#     mult_fact = jax.lax.cond(
#         class_idx != assignment,
#         lambda _: 0.0,
#         lambda _: -1.0,
#         operand=None,
#     )
#     rotation_op = RotateFFT(angle, se3_grid_search.frequency_grid, dtype=image.dtype)
#     adj_ctf2 = _compute_mv(angle, jnp.abs(ctf) ** 2, se3_grid_search.frequency_grid)

#     pert_class_avg = Class2DAverage(
#         lhs=class_average.lhs + mult_fact * adj_ctf2,
#         rhs=class_average.rhs + mult_fact * rotation_op.adj_mv(ctf * image),
#     ).get(mask_operator)

#     return se3_grid_search.search(image, pert_class_avg, ctf)


class Hartigan2DClass(Abstract2DClass):
    max_iters: int
    batch_size_per_class: int
    n_classes: int
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch

    def __init__(
        self,
        max_iters: int,
        batch_size_per_class: int,
        n_classes: int,
        se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
    ):
        self.max_iters = max_iters
        self.batch_size_per_class = batch_size_per_class
        self.n_classes = n_classes
        self.se3_grid_search = se3_grid_search

    def fit(
        self,
        key: PRNGKeyArray,
        relion_dataset: RelionParticleDataset,
        mask_operator: FourierMask,
        ds_box_size: int | None = None,
        *,
        n_images_in_parallel: int = 1,
        n_classes_in_parallel: int = 1,
        n_angles_in_parallel: int = 1,
        n_shifts_in_parallel: int = 1,
        diagnostic_output_dir: str | None = None,
    ) -> Class2DSolution:
        key, key_data = jr.split(key)
        n_images = len(relion_dataset)

        image_config = relion_dataset.parameter_file[0]["image_config"]
        image_config = BasicImageConfig(
            shape=image_config.shape,
            pixel_size=image_config.pixel_size,
            voltage_in_kilovolts=image_config.voltage_in_kilovolts,
            precompute_mode="all",
        )
        # Check if diagnostic output dir exists, if not create it
        if diagnostic_output_dir is not None:
            # delete if it exists
            if pathlib.Path(diagnostic_output_dir).exists():
                shutil.rmtree(diagnostic_output_dir)
            pathlib.Path(diagnostic_output_dir).mkdir(parents=True, exist_ok=False)

        subset_size = self.n_classes * self.batch_size_per_class
        if subset_size < n_images:
            images_subset_idx = np.asarray(
                jr.choice(
                    key_data,
                    n_images,
                    (subset_size,),
                    replace=False,
                )
            )
        else:
            images_subset_idx = np.arange(n_images)

        # Load image subset to memory
        relion_stack = relion_dataset[images_subset_idx]

        if ds_box_size is not None:
            images, image_config = downsample_images(
                images=jnp.asarray(relion_stack["images"]),
                image_config=image_config,
                target_box_size=ds_box_size,
                n_images_in_parallel=n_angles_in_parallel,
            )
            images_fft = cxim.fftn(images, axes=(-2, -1))
        else:
            images_fft = cxim.fftn(relion_stack["images"], axes=(-2, -1))

        ctfs = compute_ctf(
            relion_stack["parameters"]["transfer_theory"],
            image_config,
            n_images_in_parallel=n_images_in_parallel,
        )

        lloyd_assigner = LloydClassAssignment(
            image_config=image_config,
            mask_operator=mask_operator,
        )
        class2d_averaging = Class2DAveraging(
            n_classes=self.n_classes,
            image_config=image_config,
        )
        hart_assigner = HartiganClassAssignment(
            image_config=image_config,
            mask_operator=mask_operator,
        )

        print("Running Hartigan's algorithm for 2D classification...")
        online_solution = _run_2dclass_hartigan_kmeans(
            key=key,
            images=images_fft,
            ctfs=ctfs,
            n_classes=self.n_classes,
            lloyd_assigner=lloyd_assigner,
            hart_assigner=hart_assigner,
            class2d_averaging=class2d_averaging,
            se3_grid_search=self.se3_grid_search,
            image_config=image_config,
            mask_operator=mask_operator,
            max_iters=self.max_iters,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            n_angles_in_parallel=n_angles_in_parallel,
            n_shifts_in_parallel=n_shifts_in_parallel,
            diagnostic_output_dir=diagnostic_output_dir,
        )
        print("Computing final class averages and assignments...")
        class_averages_fft, assignments, angles, shifts = compute_final_classes(
            relion_dataset=relion_dataset,
            class_averages_as_array=online_solution.class_averages,
            lloyd_assigner=lloyd_assigner,
            class2d_averaging=class2d_averaging,
            se3_grid_search=self.se3_grid_search,
            mask_operator=mask_operator,
            ds_box_size=ds_box_size,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            n_angles_in_parallel=n_angles_in_parallel,
            n_shifts_in_parallel=n_shifts_in_parallel,
        )

        # class_averages = cxim.ifftn(online_solution.class_averages, axes=(-2, -1)).real

        # return Class2DSolution(
        #     class_averages=class_averages,
        #     assignments=online_solution.assignments,
        #     angles=online_solution.angles,
        #     shifts=online_solution.shifts,
        #     n_iters=online_solution.n_iters,
        # )

        class_averages = cxim.ifftn(class_averages_fft, axes=(-2, -1)).real

        if diagnostic_output_dir is not None:
            _plot_class_averages(
                class_averages,
                assignments,
                os.path.join(diagnostic_output_dir, "final_class_averages.png"),
                is_fft=False,
            )
            jnp.savez(
                os.path.join(diagnostic_output_dir, "final_solution.npz"),
                class_averages=class_averages_fft,
                assignments=assignments,
                angles=angles,
                shifts=shifts,
                n_iters=online_solution.n_iters,
            )
        return Class2DSolution(
            class_averages=class_averages,
            assignments=assignments,
            angles=angles,
            shifts=shifts,
            n_iters=online_solution.n_iters,
        )


# ################# Clustering Algorithms ########################


def _run_2dclass_hartigan_kmeans(
    key: PRNGKeyArray,
    images: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    n_classes: int,
    lloyd_assigner: LloydClassAssignment,
    hart_assigner: HartiganClassAssignment,
    class2d_averaging: Class2DAveraging,
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
    image_config: BasicImageConfig,
    mask_operator: FourierMask,
    *,
    max_iters: int,
    n_images_in_parallel: int,
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
    n_shifts_in_parallel: int,
    diagnostic_output_dir: str | None = None,
) -> Class2DSolution:
    key_init, key_temp = jr.split(key)
    print("Initializing classes")
    class_avgs, _, _, assignments, lp_filter = initialize_classes(
        key_init,
        images,
        ctfs,
        n_classes,
        mask_operator,
        class2d_averaging,
        image_config,
        n_images_in_parallel=n_images_in_parallel,
    )

    class_avgs_as_array = compute_class_averages(
        class_avgs, mask_operator, image_config, True, lp_filter
    )
    if diagnostic_output_dir is not None:
        _plot_class_averages(
            class_avgs_as_array,
            assignments,
            os.path.join(diagnostic_output_dir, "initial_class_averages.png"),
        )
    print("Estimating angles for initial classes")
    angles, shifts = search_angles_and_shifts_all_images(
        images_fft=images,
        ctfs=ctfs,
        class_averages_as_array=class_avgs_as_array,
        se3_grid_search=se3_grid_search,
        n_images_in_parallel=n_images_in_parallel,
        n_classes_in_parallel=n_classes_in_parallel,
        n_angles_in_parallel=n_angles_in_parallel,
        n_shifts_in_parallel=n_shifts_in_parallel,
    )

    print("Running Hartigan's algorithm for 2D classification...")
    # preliminary Lloyd run
    assignments = lloyd_assigner(
        images=images,
        ctfs=ctfs,
        angles=angles,
        shifts=shifts,
        class_averages_as_array=class_avgs_as_array,
        key=key_temp,
        uncertainty=10.0,
        n_images_in_parallel=n_images_in_parallel,
        n_classes_in_parallel=n_classes_in_parallel,
    )

    old_assignments = assignments.copy()
    old_old_assignments = assignments.copy()
    n_iters = 0

    for i in tqdm(range(max_iters)):
        n_iters += 1
        class_avgs, shifts = class2d_averaging(
            images_fft=images,
            ctfs=ctfs,
            angles=angles,
            shifts=shifts,
            assignments=assignments,
            n_images_in_parallel=n_images_in_parallel,
            centers_rhs=True,
        )

        class_avgs_as_array = compute_class_averages(
            class_avgs, mask_operator, image_config, False, None
        )
        if diagnostic_output_dir is not None:
            _plot_class_averages(
                class_avgs_as_array,
                assignments,
                os.path.join(diagnostic_output_dir, f"it_{i}_class_averages.png"),
            )

        assignments = hart_assigner(
            images=images,
            ctfs=ctfs,
            angles=angles,
            shifts=shifts,
            class_averages=class_avgs,
            curr_assignments=assignments,
            n_classes=n_classes,
            n_images_in_parallel=n_images_in_parallel,
        )
        angles, shifts = search_angles_and_shifts_all_images(
            images_fft=images,
            ctfs=ctfs,
            class_averages_as_array=class_avgs_as_array,
            se3_grid_search=se3_grid_search,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            n_angles_in_parallel=n_angles_in_parallel,
            n_shifts_in_parallel=n_shifts_in_parallel,
        )

        if jnp.all(assignments == old_assignments):
            break
        if i > 1 and jnp.all(assignments == old_old_assignments):
            break
        old_old_assignments = old_assignments.copy()
        old_assignments = assignments.copy()

    class_avgs, shifts = class2d_averaging(
        images_fft=images,
        ctfs=ctfs,
        angles=angles,
        shifts=shifts,
        assignments=assignments,
        n_images_in_parallel=n_images_in_parallel,
        centers_rhs=True,
    )

    class_avgs_as_array = compute_class_averages(
        class_avgs, mask_operator, image_config, False, None
    )
    return Class2DSolution(
        class_averages=class_avgs_as_array,
        assignments=assignments,
        angles=angles,
        shifts=shifts,
        n_iters=jnp.asarray(n_iters),
    )
