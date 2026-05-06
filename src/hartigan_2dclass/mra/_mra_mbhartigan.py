import jax.numpy as jnp
import jax.random as jr
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Float, Int, PRNGKeyArray
from tqdm import tqdm

from hartigan_2dclass.grid_search import (
    AbstractHierarchicalSE3Search,
)
from hartigan_2dclass.operators import RealMask

from ._averaging import MRAAveraging
from ._base_classes import AbstractMRA, MRASolution
from ._init_strategies import initialize_classes
from ._mra_hartigan import (
    _compute_class_averages,
    _compute_final_classes,
    _plot_class_averages,
    _search_angles_and_shifts_all_images,
    HartiganClusterAssigner,
)
from ._mra_lloyd import LloydClusterAssigner


class MBHartiganMRA(AbstractMRA):
    max_iters: int
    batch_size_per_class: int
    n_clusters: int
    se3_grid_search: AbstractHierarchicalSE3Search

    subset_batch_size: int

    def __init__(
        self,
        max_iters: int,
        batch_size_per_class: int,
        subset_batch_size: int,
        n_clusters: int,
        se3_grid_search: AbstractHierarchicalSE3Search,
    ):
        assert (
            subset_batch_size < batch_size_per_class * n_clusters
        ), "Subset batch size must be smaller than total batch size"
        self.max_iters = max_iters
        self.batch_size_per_class = batch_size_per_class
        self.subset_batch_size = subset_batch_size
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
        key_data, key_run = jr.split(key)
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

        class_averages, _, n_iters = _run_mra_mb_hartigan_kmeans(
            key_run,
            images_subset,
            self.n_clusters,
            self.subset_batch_size,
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


# ################# Clustering Algorithms ########################


def _run_mra_mb_hartigan_kmeans(
    key: PRNGKeyArray,
    images: Float[Array, "n_images y_dim x_dim"],
    n_classes: int,
    subset_batch_size: int,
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
    key_init, key_temp, key_subset = jr.split(key, 3)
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
    _plot_class_averages(class_avgs_as_array, "mbhart_init_class_averages.png")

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
            f"mbhart_it{i}_class_averages.png",
        )

        key_subset, subkey = jr.split(key_subset)
        random_subset_idx = jr.choice(
            subkey,
            images.shape[0],
            (subset_batch_size,),
            replace=False,
        )

        sub_images = images[random_subset_idx]
        sub_assignments = assignments[random_subset_idx]

        angles, shifts = _search_angles_and_shifts_all_images(
            images,
            _compute_class_averages(class_avgs, mask_operator, image_config, False, None),
            se3_grid_search,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            n_angles_in_parallel=n_angles_in_parallel,
            n_shifts_in_parallel=n_shifts_in_parallel,
        )

        sub_angles = angles[random_subset_idx]
        sub_shifts = shifts[random_subset_idx]

        sub_assignments = hart_assigner(
            images=sub_images,
            angles=sub_angles,
            shifts=sub_shifts,
            class_averages=class_avgs,
            curr_assignments=sub_assignments,
            n_classes=n_classes,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            filter=None,
        )

        assignments = assignments.at[random_subset_idx].set(sub_assignments)

        if jnp.all(assignments == old_assignments):
            break
        if i > 2 and jnp.all(assignments == old_old_assignments):
            break
        old_old_assignments = old_assignments.copy()
        old_assignments = assignments.copy()

    # now run regular hartigan
    old_assignments = assignments.copy() - 10
    old_old_assignments = assignments.copy() - 20

    for i in tqdm(range(max_iters)):
        n_iters += 1
        class_avgs = kmeans_averaging(
            images,
            angles,
            shifts,
            assignments,
            n_images_in_parallel=n_images_in_parallel,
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
