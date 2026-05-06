import cryojax.ndimage as cxim
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Float, Int, PRNGKeyArray
from tqdm import tqdm

from hartigan_2dclass.grid_search import (
    AbstractHierarchicalSE3Search,
)
from hartigan_2dclass.operators import PhaseShiftFFT, RealMask, Rotate

from ._averaging import MRAAveraging, MRAClassAverage
from ._base_classes import AbstractMRA, MRASolution
from ._init_strategies import initialize_classes
from ._mra_lloyd import LloydClusterAssigner


@eqx.filter_vmap(in_axes=(None, 0, None, None, None))
def _search_angles_and_shifts(
    image: Float[Array, "y_dim x_dim"],
    class_avg: Float[Array, "y_dim x_dim"],
    se3_grid_search: AbstractHierarchicalSE3Search,
    n_angles_in_parallel: int,
    n_shifts_in_parallel: int,
) -> tuple[Float[Array, " n_classes"], Float[Array, "n_classes 2"]]:
    angles, shifts = se3_grid_search.search(
        image,
        class_avg,
        n_angles_in_parallel=n_angles_in_parallel,
        n_shifts_in_parallel=n_shifts_in_parallel,
    )
    return angles, shifts


@eqx.filter_vmap(in_axes=(0, None, None, None, None, None))
def _search_angles_and_shifts_all_classes(
    image: Float[Array, "y_dim x_dim"],
    class_avgs: Float[Array, "n_classes y_dim x_dim"],
    se3_grid_search: AbstractHierarchicalSE3Search,
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
    n_shifts_in_parallel: int,
) -> tuple[Float[Array, "n_classes n_classes"], Float[Array, "n_classes n_classes 2"]]:
    return filter_bmap(
        lambda x: _search_angles_and_shifts(
            image, x, se3_grid_search, n_angles_in_parallel, n_shifts_in_parallel
        ),
        xs=class_avgs,
        batch_size=n_classes_in_parallel,
    )


@eqx.filter_jit
def _search_angles_and_shifts_all_images(
    images: Float[Array, "n_images y_dim x_dim"],
    class_avgs: Float[Array, "n_classes y_dim x_dim"],
    se3_grid_search: AbstractHierarchicalSE3Search,
    n_images_in_parallel: int,
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
    n_shifts_in_parallel: int,
) -> tuple[Float[Array, "n_images n_classes"], Float[Array, "n_images n_classes 2"]]:
    return filter_bmap(
        lambda x: _search_angles_and_shifts_all_classes(
            x,
            class_avgs,
            se3_grid_search,
            n_classes_in_parallel,
            n_angles_in_parallel,
            n_shifts_in_parallel,
        ),
        xs=images,
        batch_size=n_images_in_parallel,
    )


class HartiganClusterAssigner(eqx.Module):
    """Class for assigning clusters in K-means clustering using Hartigan's algorithm."""

    image_config: BasicImageConfig
    mask_operator: RealMask

    def __call__(
        self,
        images: Float[Array, "n_images y_dim x_dim"],
        angles: Float[Array, "n_images n_classes"],
        shifts: Float[Array, "n_images n_classes 2"],
        class_averages: MRAClassAverage,
        curr_assignments: Int[Array, " n_images"],
        n_classes: int,
        *,
        n_images_in_parallel: int = 1,
        n_classes_in_parallel: int = 1,
        filter=None,
    ) -> Int[Array, " n_images"]:
        return _compute_assignments_bhartigan(
            images,
            angles,
            shifts,
            class_averages,
            n_classes,
            curr_assignments,
            self.image_config,
            self.mask_operator,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            filter=filter,
        )


class HartiganMRA(AbstractMRA):
    max_iters: int
    batch_size_per_class: int
    n_clusters: int
    se3_grid_search: AbstractHierarchicalSE3Search

    def __init__(
        self,
        max_iters: int,
        batch_size_per_class: int,
        n_clusters: int,
        se3_grid_search: AbstractHierarchicalSE3Search,
    ):
        self.max_iters = max_iters
        self.batch_size_per_class = batch_size_per_class
        self.n_clusters = n_clusters
        self.se3_grid_search = se3_grid_search

    def fit(
        self,
        key: PRNGKeyArray,
        images: Float[Array, "n_images y_dim x_dim"],
        mask_operator: RealMask,
        image_config: BasicImageConfig,
        *,
        n_images_in_parallel: int = 1,
        n_classes_in_parallel: int = 1,
        n_angles_in_parallel: int = 1,
        n_shifts_in_parallel: int = 1,
    ) -> MRASolution:
        # Load
        key_data, key_init = jr.split(key)
        # image_config.precompute_mode = "all"

        subset_size = self.n_clusters * self.batch_size_per_class
        if subset_size < images.shape[0]:
            images_subset = jr.choice(
                key_data,
                images,
                (subset_size,),
                replace=False,
            )
        else:
            images_subset = images

        lloyd_assigner = LloydClusterAssigner(
            image_config=image_config,
            mask_operator=mask_operator,
        )
        hart_assigner = HartiganClusterAssigner(
            image_config=image_config,
            mask_operator=mask_operator,
        )
        kmeans_averaging = MRAAveraging(
            n_clusters=self.n_clusters,
            image_config=image_config,
        )

        class_averages, _, n_iters = _run_mra_hartigan_kmeans(
            key_init,
            images_subset,
            self.n_clusters,
            lloyd_assigner,
            hart_assigner,
            kmeans_averaging,
            se3_grid_search=self.se3_grid_search,
            image_config=image_config,
            mask_operator=mask_operator,
            max_iters=self.max_iters,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            n_angles_in_parallel=n_angles_in_parallel,
            n_shifts_in_parallel=n_shifts_in_parallel,
        )

        class_averages, assignments, angles, shifts = _compute_final_classes(
            images,
            class_averages,
            lloyd_assigner,
            kmeans_averaging,
            angle_grid_search=self.se3_grid_search,
            mask_operator=mask_operator,
            image_config=image_config,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            n_angles_in_parallel=n_angles_in_parallel,
            n_shifts_in_parallel=n_shifts_in_parallel,
        )

        return MRASolution(
            class_averages=class_averages,
            assignments=assignments,
            angles=angles,
            shifts=shifts,
            n_iters=jnp.asarray(n_iters),
        )


def _apply_mv_rotation_and_shift(
    image,
    rotation_op: Rotate,
    shift_op: PhaseShiftFFT,
):
    return cxim.irfftn(shift_op.mv(cxim.rfftn(rotation_op.mv(image))))
    # return rotation_op.mv(image)


def _apply_adj_mv_rotation_and_shift(
    image,
    rotation_op: Rotate,
    shift_op: PhaseShiftFFT,
):
    return rotation_op.adj_mv(cxim.irfftn(shift_op.adj_mv(cxim.rfftn(image))))
    # return rotation_op.adj_mv(image)


#### Assignment utils ####
def _compute_hartigan_score(
    image: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    mra_class_avg: MRAClassAverage,
    centroid_idx: Int[Array, ""],
    assignment: Int[Array, ""],
    image_config: BasicImageConfig,
    mask_operator: RealMask,
    filter,
):
    sign = jax.lax.cond(
        centroid_idx != assignment,
        lambda _: 1.0,
        lambda _: -1.0,
        operand=None,
    )

    coordinate_grid = image_config.get_coordinate_grid(physical=False)
    frequency_grid = image_config.get_frequency_grid(physical=False, full=False)

    rotation_op = Rotate(angle, coordinate_grid, dtype=image.dtype)
    shift_op = PhaseShiftFFT(offset=shift, frequency_grid=frequency_grid)

    # A_i^* A_i
    adj_op_eval = _apply_adj_mv_rotation_and_shift(
        jnp.ones_like(image), rotation_op, shift_op
    )

    # \mu
    class_avg = mra_class_avg.get(mask_operator, image_config=image_config, filter=filter)

    # \mu perturbed
    pert_class_avg = MRAClassAverage(
        lhs=mra_class_avg.lhs + sign * adj_op_eval,
        rhs=mra_class_avg.rhs
        + sign * _apply_adj_mv_rotation_and_shift(image, rotation_op, shift_op),
    ).get(mask_operator, image_config=image_config, filter=filter)

    perturbation_norm = jnp.sum(
        jnp.abs(jnp.sqrt(mra_class_avg.lhs) * (class_avg - pert_class_avg)) ** 2,
        axis=(-2, -1),
    )

    distance_to_perturbed = jnp.sum(
        jnp.abs(
            image
            - mask_operator(
                _apply_mv_rotation_and_shift(pert_class_avg, rotation_op, shift_op)
            )
        )
        ** 2,
        axis=(-2, -1),
    )

    hartigan_score = distance_to_perturbed + sign * perturbation_norm

    return hartigan_score


@eqx.filter_vmap(in_axes=(None, 0, 0, 0, 0, 0, None, None, None, None))
def _compute_hartigan_score_per_centroid(
    image: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    mra_class_avg: MRAClassAverage,
    centroid_idx: Int[Array, ""],
    cluster_population: Int[Array, ""],
    assignment: Int[Array, ""],
    image_config: BasicImageConfig,
    mask_operator: RealMask,
    filter,
) -> Float[Array, ""]:
    return jax.lax.cond(
        jnp.logical_and(centroid_idx == assignment, cluster_population <= 1),
        lambda _: -jnp.inf,
        lambda _: _compute_hartigan_score(
            image,
            angle,
            shift,
            mra_class_avg,
            centroid_idx,
            assignment,
            image_config,
            mask_operator,
            filter,
        ),
        operand=None,
    )


@eqx.filter_vmap(in_axes=(0, 0, 0, None, None, None, 0, None, None, None, None))
def _compute_hartigan_score_per_image(
    image: Float[Array, "y_dim x_dim"],
    angles_per_class: Float[Array, " n_classes"],
    shifts_per_class: Float[Array, "n_classes 2"],
    mra_class_avgs: MRAClassAverage,
    cluster_population: Int[Array, " n_classes"],
    n_clusters: int,
    assignment: Int[Array, ""],
    image_config: BasicImageConfig,
    mask_operator: RealMask,
    n_classes_in_parallel: int,
    filter,
):
    return filter_bmap(
        lambda x: _compute_hartigan_score_per_centroid(
            image,
            x[0],
            x[1],
            x[2],
            x[3],
            x[4],
            assignment,
            image_config,
            mask_operator,
            filter,
        ),
        xs=(
            angles_per_class,
            shifts_per_class,
            mra_class_avgs,
            jnp.arange(n_clusters),
            cluster_population,
        ),
        batch_size=n_classes_in_parallel,
    )


@eqx.filter_jit
def _compute_assignments_bhartigan(
    images: Float[Array, "n_images y_dim x_dim"],
    angles: Float[Array, "n_images n_classes"],
    shifts: Float[Array, "n_images n_classes 2"],
    class_averages: MRAClassAverage,
    n_clusters: int,
    assignments: Int[Array, " n_images"],
    image_config: BasicImageConfig,
    mask_operator: RealMask,
    n_images_in_parallel: int,
    n_classes_in_parallel: int,
    filter,
):
    cluster_population = jnp.bincount(assignments, length=n_clusters)
    scores = filter_bmap(
        lambda x: _compute_hartigan_score_per_image(
            x[0],
            x[1],
            x[2],
            class_averages,
            cluster_population,
            n_clusters,
            x[3],
            image_config,
            mask_operator,
            n_classes_in_parallel,
            filter,
        ),
        xs=(images, angles, shifts, assignments),
        batch_size=n_images_in_parallel,
    )
    return jnp.argmin(scores, axis=1)


# ################# Clustering Algorithms ########################


@eqx.filter_vmap(in_axes=(0, None, None, None, None))
def _compute_class_averages(
    class_averages_as_object: MRAClassAverage,
    mask_operator: RealMask,
    image_config: BasicImageConfig,
    centers_image,
    filter,
):
    return class_averages_as_object.get(
        mask_operator, image_config, centers_image, filter
    )


def _plot_class_averages(class_averages_as_array, filename):
    n_classes = class_averages_as_array.shape[0]
    fig, ax = plt.subplots(1, n_classes, figsize=(n_classes * 3, 3))
    for i in range(n_classes):
        ax[i].imshow(class_averages_as_array[i], cmap="gray")
        ax[i].set_title(f"Class {i}")
        ax[i].axis("off")
    # do not show the plot, just save it
    plt.savefig(filename)
    plt.close(fig)


def _run_mra_hartigan_kmeans(
    key: PRNGKeyArray,
    images: Float[Array, "n_images y_dim x_dim"],
    n_classes: int,
    lloyd_assigner: LloydClusterAssigner,
    hart_assigner: HartiganClusterAssigner,
    kmeans_averaging: MRAAveraging,
    se3_grid_search: AbstractHierarchicalSE3Search,
    image_config: BasicImageConfig,
    mask_operator: RealMask,
    *,
    max_iters: int,
    n_images_in_parallel: int,
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
    n_shifts_in_parallel: int,
) -> tuple[Float[Array, "n_classes y_dim x_dim"], Int[Array, " n_images"], int]:
    key_init, key_temp = jr.split(key)
    print("Initializing classes")
    class_avgs, _, _, assignments, lp_filter = initialize_classes(
        key_init,
        images,
        n_classes,
        mask_operator,
        kmeans_averaging,
        image_config,
        n_images_in_parallel=n_images_in_parallel,
    )

    class_avgs_as_array = _compute_class_averages(
        class_avgs, mask_operator, image_config, True, lp_filter
    )
    _plot_class_averages(class_avgs_as_array, "hart_init_class_averages.png")

    # centroids = kmeans_averaging.mask_operator(centroids)
    angles, shifts = _search_angles_and_shifts_all_images(
        images,
        class_avgs_as_array,
        se3_grid_search,
        n_images_in_parallel=n_images_in_parallel,
        n_classes_in_parallel=n_classes_in_parallel,
        n_angles_in_parallel=n_angles_in_parallel,
        n_shifts_in_parallel=n_shifts_in_parallel,
    )

    # preliminary Lloyd run
    assignments = lloyd_assigner(
        images,
        angles,
        shifts,
        class_avgs_as_array,
        key=key_temp,
        uncertainty=10.0,
        n_images_in_parallel=n_images_in_parallel,
        n_classes_in_parallel=n_classes_in_parallel,
    )

    # assignments = hart_assigner(
    #     images=images,
    #     angles=angles,
    #     shifts=shifts,
    #     class_averages=class_avgs,
    #     curr_assignments=assignments,
    #     n_classes=n_classes,
    #     n_images_in_parallel=n_images_in_parallel,
    #     n_classes_in_parallel=n_classes_in_parallel,
    #     filter=lp_filter
    # )

    # class_avgs = kmeans_averaging(
    #     images,
    #     angles,
    #     assignments,
    #     n_images_in_parallel=n_images_in_parallel,
    # )
    # angles = filter_bmap(
    #     lambda x: vmaped_angle_search(
    #         x, class_avgs.get(mask_operator), se3_grid_search
    #     ),
    #     xs=images,
    #     batch_size=n_images_in_parallel,
    # )
    # assignments = lloyd_assigner(
    #     images,
    #     angles,
    #     class_avgs.get(mask_operator),
    #     n_images_in_parallel=n_images_in_parallel,
    # )

    old_assignments = assignments.copy() - 10
    old_old_assignments = assignments.copy() - 20
    n_iters = 0

    for i in tqdm(range(max_iters)):
        n_iters += 1
        class_avgs = kmeans_averaging(
            images,
            angles,
            shifts,
            assignments,
            n_images_in_parallel=n_images_in_parallel,
        )
        _plot_class_averages(
            _compute_class_averages(class_avgs, mask_operator, image_config, False, None),
            f"hart_it{i}_class_averages.png",
        )

        angles, shifts = _search_angles_and_shifts_all_images(
            images,
            _compute_class_averages(class_avgs, mask_operator, image_config, False, None),
            se3_grid_search,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            n_angles_in_parallel=n_angles_in_parallel,
            n_shifts_in_parallel=n_shifts_in_parallel,
        )

        assignments = hart_assigner(
            images=images,
            angles=angles,
            shifts=shifts,
            class_averages=class_avgs,
            curr_assignments=assignments,
            n_classes=n_classes,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            filter=None,
        )

        if jnp.all(assignments == old_assignments):
            break
        if i > 2 and jnp.all(assignments == old_old_assignments):
            break
        old_old_assignments = old_assignments.copy()
        old_assignments = assignments.copy()

    class_averages = _compute_class_averages(
        class_avgs, mask_operator, image_config, True, None
    )
    return class_averages, assignments, n_iters


### Probably move to another module
def _compute_final_classes(
    images: Float[Array, "n_images y_dim x_dim"],
    class_averages_as_array: Float[Array, "n_classes y_dim x_dim"],
    lloyd_assigner: LloydClusterAssigner,
    kmeans_averaging: MRAAveraging,
    angle_grid_search: AbstractHierarchicalSE3Search,
    mask_operator: RealMask,
    image_config: BasicImageConfig,
    *,
    n_images_in_parallel: int,
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
    n_shifts_in_parallel: int,
) -> tuple[
    Float[Array, "n_classes y_dim x_dim"],
    Int[Array, " n_images"],
    Float[Array, "n_images n_classes"],
    Float[Array, "n_images n_classes 2"],
]:
    angles, shifts = _search_angles_and_shifts_all_images(
        images,
        class_averages_as_array,
        angle_grid_search,
        n_images_in_parallel=n_images_in_parallel,
        n_classes_in_parallel=n_classes_in_parallel,
        n_angles_in_parallel=n_angles_in_parallel,
        n_shifts_in_parallel=n_shifts_in_parallel,
    )
    # n_clusters = class_averages_as_array.shape[0]
    # angles = jnp.zeros((images.shape[0], n_clusters))

    assignments = lloyd_assigner(
        images,
        angles,
        shifts,
        class_averages_as_array,
        n_images_in_parallel=n_images_in_parallel,
        n_classes_in_parallel=n_classes_in_parallel,
    )
    class_avgs_as_object = kmeans_averaging(
        images,
        angles,
        shifts,
        assignments,
        n_images_in_parallel=n_images_in_parallel,
    )

    class_averages = _compute_class_averages(
        class_avgs_as_object, mask_operator, image_config, True, None
    )

    return class_averages, assignments, angles, shifts
