from typing import Literal

import cryojax.ndimage as cxim
import jax.numpy as jnp
import jax.random as jr
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float, Int, PRNGKeyArray
from tqdm import tqdm

from hartigan_2dclass.grid_search import (
    FourierSpaceHierarchicalAngleSearch,
)
from hartigan_2dclass.operators import FourierMask

from ._assignment import LloydClusterAssigner
from ._averaging import Class2DAveraging
from ._base_classes import Abstract2DClass
from ._grid_search_utils import vmaped_angle_search_with_ctf
from ._init_strategies import initialize_classes


class Lloyd2DClass(Abstract2DClass):
    max_iters: int
    batch_size_per_class: int
    n_classes: int
    angle_grid_search: FourierSpaceHierarchicalAngleSearch

    def __init__(
        self,
        max_iters: int,
        batch_size_per_class: int,
        n_classes: int,
        angle_grid_search: FourierSpaceHierarchicalAngleSearch,
    ):
        self.max_iters = max_iters
        self.batch_size_per_class = batch_size_per_class
        self.n_classes = n_classes
        self.angle_grid_search = angle_grid_search

    def fit(
        self,
        key: PRNGKeyArray,
        images: Float[Array, "n_images y_dim x_dim"],
        ctfs: Float[Array, "n_images y_dim x_dim"],
        mask_operator: FourierMask,
        image_config: BasicImageConfig,
        init_method: Literal["kmeans++", "random centers", "random partition"],
        *,
        n_images_in_parallel: int = 1,
    ):
        images = cxim.fftn(images, axes=(-2, -1))
        key_data, key_init = jr.split(key)
        frequency_grid = image_config.get_frequency_grid(physical=False, full=True)

        subset_size = self.n_classes * self.batch_size_per_class
        if subset_size < images.shape[0]:
            images_subset_idx = jr.choice(
                key_data,
                images.shape[0],
                (subset_size,),
                replace=False,
            )
            images_subset = images[images_subset_idx]
            ctfs_subset = ctfs[images_subset_idx]
        else:
            images_subset = images
            ctfs_subset = ctfs

        lloyd_assigner = LloydClusterAssigner(
            frequency_grid=frequency_grid,
            mask_operator=mask_operator,
        )
        class2d_averaging = Class2DAveraging(
            n_classes=self.n_classes,
            frequency_grid=frequency_grid,
        )

        print("Initializing class averages...")
        initial_class_avgs = initialize_classes(
            init_method=init_method,
            key=key_init,
            images=images_subset,
            ctfs=ctfs_subset,
            n_classes=self.n_classes,
            angle_grid_search=self.angle_grid_search,
            mask_operator=mask_operator,
            class2d_averaging=class2d_averaging,
            lloyd_assigner=lloyd_assigner,
            image_config=image_config,
            n_images_in_parallel=n_images_in_parallel,
        )

        print("Estimating angles for initial classes")
        angles = filter_bmap(
            lambda x: vmaped_angle_search_with_ctf(
                x[0], x[1], initial_class_avgs, self.angle_grid_search
            ),
            xs=(images_subset, ctfs_subset),
            batch_size=n_images_in_parallel,
        )
        # n_classes = initial_class_avgs.shape[0]
        # angles = jnp.zeros((images_subset.shape[0], n_classes))

        print("Running Lloyd's algorithm for 2D classification...")
        class_averages, _, n_iters = _run_2dclass_lloyd_kmeans(
            images_subset,
            ctfs_subset,
            angles,
            initial_class_avgs,
            lloyd_assigner,
            class2d_averaging,
            angle_grid_search=self.angle_grid_search,
            max_iters=self.max_iters,
            n_images_in_parallel=n_images_in_parallel,
        )

        print("Computing final class averages and assignments...")
        class_averages, assignments, angles = _compute_final_classes(
            images,
            ctfs,
            class_averages,
            lloyd_assigner,
            class2d_averaging,
            angle_grid_search=self.angle_grid_search,
            n_images_in_parallel=n_images_in_parallel,
        )

        class_averages = cxim.ifftn(class_averages, axes=(-2, -1)).real

        return class_averages, assignments, n_iters, angles


def _run_2dclass_lloyd_kmeans(
    images: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    angles: Float[Array, "n_images n_classes"],
    initial_class_avgs: Complex[Array, "n_classes y_dim x_dim"],
    lloyd_assigner: LloydClusterAssigner,
    class2d_averaging: Class2DAveraging,
    angle_grid_search: FourierSpaceHierarchicalAngleSearch,
    max_iters: int,
    n_images_in_parallel: int,
) -> tuple[Float[Array, "n_classes y_dim x_dim"], Int[Array, " n_images"], int]:
    class_avgs_as_array = initial_class_avgs.copy()
    # class_avgs = lloyd_assigner.mask_operator(class_avgs)

    assignments = lloyd_assigner(
        images,
        ctfs,
        angles,
        class_avgs_as_array,
        n_images_in_parallel=n_images_in_parallel,
    )
    old_assignments = assignments.copy()
    n_iters = 0

    for _ in tqdm(range(max_iters)):
        n_iters += 1
        class_avgs_as_array = class2d_averaging(
            images,
            ctfs,
            angles,
            assignments,
            n_images_in_parallel=n_images_in_parallel,
        ).get(lloyd_assigner.mask_operator)

        angles = filter_bmap(
            lambda x: vmaped_angle_search_with_ctf(
                x[0], x[1], class_avgs_as_array, angle_grid_search
            ),
            xs=(images, ctfs),
            batch_size=n_images_in_parallel,
        )

        assignments = lloyd_assigner(
            images,
            ctfs,
            angles,
            class_avgs_as_array,
            n_images_in_parallel=n_images_in_parallel,
        )

        if jnp.all(assignments == old_assignments):
            break
        old_assignments = assignments.copy()
    return class_avgs_as_array, assignments, n_iters


def _compute_final_classes(
    images: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    class_averages_as_array: Complex[Array, "n_classes y_dim x_dim"],
    lloyd_assigner: LloydClusterAssigner,
    class2d_averaging: Class2DAveraging,
    angle_grid_search: FourierSpaceHierarchicalAngleSearch,
    n_images_in_parallel: int,
):
    angles = filter_bmap(
        lambda x: vmaped_angle_search_with_ctf(
            x[0], x[1], class_averages_as_array, angle_grid_search
        ),
        xs=(images, ctfs),
        batch_size=n_images_in_parallel,
    )
    # n_classes = class_averages_as_array.shape[0]
    # angles = jnp.zeros((images.shape[0], n_classes))

    assignments = lloyd_assigner(
        images,
        ctfs,
        angles,
        class_averages_as_array,
        n_images_in_parallel=n_images_in_parallel,
    )

    class_averages = class2d_averaging(
        images,
        ctfs,
        angles,
        assignments,
        n_images_in_parallel=n_images_in_parallel,
    ).get(lloyd_assigner.mask_operator)

    return class_averages, assignments, angles
