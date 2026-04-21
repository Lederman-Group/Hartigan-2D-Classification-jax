from typing import Literal

import cryojax.ndimage as cxim
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float, Int, PRNGKeyArray
from tqdm import tqdm

from hartigan_2dclass.grid_search import (
    FourierSpaceHierarchicalAngleSearch,
)
from hartigan_2dclass.operators import FourierMask, RotateFFT

from ._assignment import BaseClassAssignment, LloydClusterAssigner
from ._averaging import Class2DAverage, Class2DAveraging
from ._base_classes import Abstract2DClass
from ._grid_search_utils import vmaped_angle_search_with_ctf
from ._init_strategies import initialize_classes
from ._jax_util import (
    _compute_mv,
)


@eqx.filter_jit
@eqx.filter_vmap(in_axes=(0, 0, 0, 0, None, None, None, None))
@eqx.filter_vmap(in_axes=(None, None, None, 0, 0, 0, None, None))
def vmaped_angle_search_with_ctf_hart(
    image: Complex[Array, " y_dim x_dim"],
    ctf: Float[Array, " y_dim x_dim"],
    assignment: Int[Array, ""],
    angle: Float[Array, ""],
    class_average: Class2DAveraging,
    class_idx: Int[Array, ""],
    angle_grid_search: FourierSpaceHierarchicalAngleSearch,
    mask_operator: FourierMask,
) -> Float[Array, ""]:
    mult_fact = jax.lax.cond(
        class_idx != assignment,
        lambda _: 0.0,
        lambda _: -1.0,
        operand=None,
    )
    rotation_op = RotateFFT(angle, angle_grid_search.frequency_grid, dtype=image.dtype)
    adj_ctf2 = _compute_mv(angle, jnp.abs(ctf) ** 2, angle_grid_search.frequency_grid)

    pert_class_avg = Class2DAverage(
        lhs=class_average.lhs + mult_fact * adj_ctf2,
        rhs=class_average.rhs + mult_fact * rotation_op.adj_mv(ctf * image),
    ).get(mask_operator)

    return angle_grid_search.search(image, pert_class_avg, ctf)


class HartiganClusterAssigner(BaseClassAssignment):
    """Class for assigning clusters in K-means clustering using Hartigan's algorithm."""

    frequency_grid: Float[Array, "y_dim x_dim 2"]
    mask_operator: FourierMask

    def __call__(
        self,
        images: Complex[Array, "n_images y_dim x_dim"],
        ctfs: Float[Array, "n_images y_dim x_dim"],
        angles: Float[Array, "n_images n_classes"],
        mra_class_avgs: Class2DAverage,
        curr_assignments: Int[Array, " n_images"],
        n_classes: int,
        *,
        n_images_in_parallel: int = 1,
    ) -> Int[Array, " n_images"]:
        return _compute_assignments_bhartigan(
            images,
            ctfs,
            angles,
            mra_class_avgs,
            curr_assignments,
            n_classes,
            self.frequency_grid,
            self.mask_operator,
            n_images_in_parallel=n_images_in_parallel,
        )


class Hartigan2DClass(Abstract2DClass):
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
        # Load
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
        hart_assigner = HartiganClusterAssigner(
            frequency_grid=frequency_grid,
            mask_operator=mask_operator,
        )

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
        # angles = jnp.zeros((images.shape[0], self.n_classes))

        class_averages, assignments, n_iters = _run_2dclass_hartigan_kmeans(
            images_subset,
            ctfs_subset,
            initial_class_avgs,
            lloyd_assigner,
            hart_assigner,
            class2d_averaging,
            mask_operator=mask_operator,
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


#### Assignment utils ####
def _compute_hartigan_score_single(
    image: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    class_average: Class2DAverage,
    class_idx: Int[Array, ""],
    assignment: Int[Array, ""],
    frequency_grid: Float[Array, "y_dim x_dim 2"],
    mask_operator: FourierMask,
):
    sign = jax.lax.cond(
        class_idx != assignment,
        lambda _: 1.0,
        lambda _: -1.0,
        operand=None,
    )
    rotation_op = RotateFFT(angle, frequency_grid, dtype=image.dtype)
    adj_ctf2 = _compute_mv(angle, jnp.abs(ctf) ** 2, frequency_grid)

    pert_class_avg = Class2DAverage(
        lhs=class_average.lhs + sign * adj_ctf2,
        rhs=class_average.rhs + sign * rotation_op.adj_mv(ctf * image),
    ).get(mask_operator)

    perturbation_norm = jnp.sum(
        jnp.abs(
            jnp.sqrt(class_average.lhs)
            * (class_average.get(mask_operator) - pert_class_avg)
        )
        ** 2,
        axis=(-2, -1),
    )

    distance_to_perturbed = jnp.sum(
        jnp.abs(image - mask_operator(ctf * rotation_op.mv(pert_class_avg))) ** 2,
        axis=(-2, -1),
    )

    # distance_to_perturbed = jnp.sum(
    #     jnp.abs(mask_operator(image - ctf * rotation_op.mv(pert_class_avg))) ** 2,
    #     axis=(-2, -1),
    # )

    hartigan_score = distance_to_perturbed + sign * perturbation_norm

    return hartigan_score


@eqx.filter_vmap(in_axes=(0, 0, 0, None, None, None, 0, None, None))
@eqx.filter_vmap(in_axes=(None, None, 0, 0, 0, 0, None, None, None))
def _compute_hartigan_score(
    image: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    class_avg: Class2DAverage,
    class_idx: Int[Array, ""],
    cluster_population: Int[Array, ""],
    assignment: Int[Array, ""],
    frequency_grid: Float[Array, "y_dim x_dim 2"],
    mask_operator: FourierMask,
):
    return jax.lax.cond(
        jnp.logical_and(class_idx == assignment, cluster_population <= 1),
        lambda _: -jnp.inf,
        lambda _: _compute_hartigan_score_single(
            image,
            ctf,
            angle,
            class_avg,
            class_idx,
            assignment,
            frequency_grid,
            mask_operator,
        ),
        operand=None,
    )


@eqx.filter_jit
def _compute_assignments_bhartigan(
    images: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    angles: Float[Array, "n_images n_classes"],
    mra_class_avgs: Class2DAverage,
    assignments: Int[Array, " n_images"],
    n_classes: int,
    frequency_grid: Float[Array, "y_dim x_dim 2"],
    mask_operator: FourierMask,
    n_images_in_parallel: int,
):
    cluster_population = jnp.bincount(assignments, length=n_classes)
    scores = filter_bmap(
        lambda x: _compute_hartigan_score(
            x[0],
            x[1],
            x[2],
            mra_class_avgs,
            jnp.arange(n_classes),
            cluster_population,
            x[3],
            frequency_grid,
            mask_operator,
        ),
        xs=(images, ctfs, angles, assignments),
        batch_size=n_images_in_parallel,
    )
    return jnp.argmin(scores, axis=1)


# ################# Clustering Algorithms ########################


def _run_2dclass_hartigan_kmeans(
    images: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    initial_class_avgs: Float[Array, "n_classes y_dim x_dim"],
    lloyd_assigner: LloydClusterAssigner,
    hart_assigner: HartiganClusterAssigner,
    class2d_averaging: Class2DAveraging,
    mask_operator: FourierMask,
    angle_grid_search: FourierSpaceHierarchicalAngleSearch,
    max_iters=100,
    *,
    n_images_in_parallel=1,
) -> tuple[Complex[Array, "n_classes y_dim x_dim"], Int[Array, " n_images"], int]:
    n_classes = initial_class_avgs.shape[0]
    # centroids = class2d_averaging.mask_operator(centroids)

    print("Estimating angles for initial classes")
    angles = filter_bmap(
        lambda x: vmaped_angle_search_with_ctf(
            x[0], x[1], initial_class_avgs, angle_grid_search
        ),
        xs=(images, ctfs),
        batch_size=n_images_in_parallel,
    )

    print("Running Hartigan's algorithm for 2D classification...")
    # preliminary Lloyd run
    assignments = lloyd_assigner(
        images,
        ctfs,
        angles,
        initial_class_avgs,
        n_images_in_parallel=n_images_in_parallel,
    )
    # class_avgs = class2d_averaging(
    #     images,
    #     ctfs,
    #     angles,
    #     assignments,
    #     n_images_in_parallel=n_images_in_parallel,
    # )
    # angles = filter_bmap(
    #     lambda x: vmaped_angle_search_with_ctf(
    #         x[0], x[1], class_avgs.get(mask_operator), angle_grid_search
    #     ),
    #     xs=(images, ctfs),
    #     batch_size=n_images_in_parallel,
    # )
    # assignments = lloyd_assigner(
    #     images,
    #     ctfs,
    #     angles,
    #     class_avgs.get(mask_operator),
    #     n_images_in_parallel=n_images_in_parallel,
    # )

    old_assignments = assignments.copy()
    old_old_assignments = assignments.copy()
    n_iters = 0

    for i in tqdm(range(max_iters)):
        n_iters += 1
        class_avgs = class2d_averaging(
            images,
            ctfs,
            angles,
            assignments,
            n_images_in_parallel=n_images_in_parallel,
        )

        angles = filter_bmap(
            lambda x: vmaped_angle_search_with_ctf(
                x[0], x[1], class_avgs.get(mask_operator), angle_grid_search
            ),
            xs=(images, ctfs),
            batch_size=n_images_in_parallel,
        )

        # angles = filter_bmap(
        #     lambda x: vmaped_angle_search_with_ctf_hart(
        #         x[0],
        #         x[1],
        #         x[2],
        #         x[3],
        #         class_avgs,
        #         jnp.arange(n_classes),
        #         angle_grid_search,
        #         mask_operator,
        #     ),
        #     xs=(images, ctfs, assignments, angles),
        #     batch_size=n_images_in_parallel,
        # )

        assignments = hart_assigner(
            images=images,
            ctfs=ctfs,
            angles=angles,
            mra_class_avgs=class_avgs,
            curr_assignments=assignments,
            n_classes=n_classes,
            n_images_in_parallel=n_images_in_parallel,
        )

        if jnp.all(assignments == old_assignments):
            break
        if i > 1 and jnp.all(assignments == old_old_assignments):
            break
        old_old_assignments = old_assignments.copy()
        old_assignments = assignments.copy()
    return class_avgs.get(mask_operator), assignments, n_iters


### Probably move to another module
def _compute_final_classes(
    images: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    class_averages_as_array: Complex[Array, "n_classes y_dim x_dim"],
    lloyd_assigner: LloydClusterAssigner,
    class2d_averaging: Class2DAveraging,
    angle_grid_search: FourierSpaceHierarchicalAngleSearch,
    *,
    n_images_in_parallel: int = 1,
):
    # n_classes = class_averages_as_array.shape[0]
    # angles = jnp.zeros((images.shape[0], n_classes))
    angles = filter_bmap(
        lambda x: vmaped_angle_search_with_ctf(
            x[0], x[1], class_averages_as_array, angle_grid_search
        ),
        xs=(images, ctfs),
        batch_size=n_images_in_parallel,
    )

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
