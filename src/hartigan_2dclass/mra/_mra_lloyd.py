import cryojax.ndimage as cxim
import equinox as eqx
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


class LloydClusterAssigner(eqx.Module):
    """Class for assigning clusters in K-means clustering using Lloyd's algorithm."""

    image_config: BasicImageConfig
    mask_operator: RealMask

    def __call__(
        self,
        images: Float[Array, "n_images y_dim x_dim"],
        angles: Float[Array, "n_images n_classes"],
        shifts: Float[Array, "n_images n_classes 2"],
        class_averages_as_array: Float[Array, "n_classes y_dim x_dim"],
        *,
        key: PRNGKeyArray | None = None,
        uncertainty: float = 0.0,
        n_images_in_parallel: int = 1,
        n_classes_in_parallel: int = 1,
    ) -> Int[Array, " n_images"]:
        return _compute_lloyd_assignments(
            images,
            angles,
            shifts,
            class_averages_as_array,
            self.image_config,
            self.mask_operator,
            key=key,
            uncertainty=uncertainty,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
        )


class LloydMRA(AbstractMRA):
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
        """
        Run Multireference Alignment using Lloyd's algorithm for K-means clustering.

        **Arguments:**
        - `key`: JAX PRNG key for random number generation.
        - `images`: A batch of 2D images to be classified,
            with shape (n_images, y_dim, x_dim).
        - `mask_operator`: A RealMask operator to apply to class
            averages during distance computation.
        - `image_config`: Configuration object containing image properties
            like pixel size and dimensions.
        - `n_images_in_parallel`: Number of images to process in parallel
            during assignment and averaging.
        - `n_classes_in_parallel`: Number of classes to process in parallel
            during assignment and averaging.
        - `n_angles_in_parallel`: Number of angles to process in parallel
            during angle search.
        - `n_shifts_in_parallel`: Number of shifts to process in parallel
            during shift search.

        **Returns:**
        - `class_averages`: The final class averages after convergence,
            with shape (n_classes, y_dim, x_dim).
        - `assignments`: An array of shape (n_images,) containing the
            assigned class index for each image.
        - `angles`: An array of shape (n_images, n_classes) containing the
            optimal in-plane rotation angle for each image and class.
        - `shifts`: An array of shape (n_images, n_classes, 2) containing the
            optimal x and y shifts for each image and class.
        - `n_iters`: The number of iterations taken to converge.
        """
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
        kmeans_averaging = MRAAveraging(
            n_clusters=self.n_clusters,
            image_config=image_config,
        )

        # import matplotlib.pyplot as plt
        # fig, ax = plt.subplots(1, self.n_clusters, figsize=(15, 5))
        # for i in range(self.n_clusters):
        #     ax[i].imshow(initial_class_avgs[i], cmap="gray")

        # fig.savefig("initial_class_avgs.png")

        print("Running Lloyd's algorithm for MRA")
        class_averages, _, n_iters = _run_mra_lloyd_kmeans(
            key_init,
            images_subset,
            self.n_clusters,
            lloyd_assigner,
            kmeans_averaging,
            image_config=image_config,
            max_iters=self.max_iters,
            se3_grid_search=self.se3_grid_search,
            mask_operator=mask_operator,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            n_angles_in_parallel=n_angles_in_parallel,
            n_shifts_in_parallel=n_shifts_in_parallel,
        )

        print("Computing final classes")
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


@eqx.filter_vmap(in_axes=(0, None, None, None, None))
def _compute_class_averages(
    class_averages_as_object: MRAClassAverage,
    mask_operator: RealMask,
    image_config: BasicImageConfig,
    centers_image: bool,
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


def _run_mra_lloyd_kmeans(
    key: PRNGKeyArray,
    images: Float[Array, "n_images y_dim x_dim"],
    n_classes: int,
    lloyd_assigner: LloydClusterAssigner,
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
    initial_class_avgs, _, _, _, lp_filter = initialize_classes(
        key_init,
        images,
        n_classes,
        mask_operator,
        kmeans_averaging,
        image_config,
        n_images_in_parallel=n_images_in_parallel,
    )

    class_avgs_as_array = _compute_class_averages(
        initial_class_avgs, mask_operator, image_config, True, lp_filter
    )
    # class_avgs = lloyd_assigner.mask_operator(class_avgs)

    _plot_class_averages(class_avgs_as_array, "lloyd_init_class_averages.png")
    angles, shifts = _search_angles_and_shifts_all_images(
        images,
        class_avgs_as_array,
        se3_grid_search,
        n_images_in_parallel=n_images_in_parallel,
        n_classes_in_parallel=n_classes_in_parallel,
        n_angles_in_parallel=n_angles_in_parallel,
        n_shifts_in_parallel=n_shifts_in_parallel,
    )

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
    old_assignments = assignments.copy()
    n_iters = 0

    for i in tqdm(range(max_iters)):
        n_iters += 1
        class_avgs_as_object = kmeans_averaging(
            images,
            angles,
            shifts,
            assignments,
            n_images_in_parallel=n_images_in_parallel,
        )

        class_avgs_as_array = _compute_class_averages(
            class_avgs_as_object,
            mask_operator,
            image_config,
            False,
            None,
        )
        _plot_class_averages(
            class_avgs_as_array,
            f"lloyd_it{i}_class_averages.png",
        )

        angles, shifts = _search_angles_and_shifts_all_images(
            images,
            class_avgs_as_array,
            se3_grid_search,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            n_angles_in_parallel=n_angles_in_parallel,
            n_shifts_in_parallel=n_shifts_in_parallel,
        )

        assignments = lloyd_assigner(
            images,
            angles,
            shifts,
            class_avgs_as_array,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
        )

        if jnp.all(assignments == old_assignments):
            break
        old_assignments = assignments.copy()
    return class_avgs_as_array, assignments, n_iters


############# Assignment


@eqx.filter_vmap(in_axes=(None, 0, 0, 0, None, None))
def _compute_distance(
    image: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    class_avg: Float[Array, "y_dim x_dim"],
    image_config: BasicImageConfig,
    mask_operator: RealMask,
) -> Float[Array, ""]:
    coordinate_grid = image_config.get_coordinate_grid(physical=False)
    frequency_grid = image_config.get_frequency_grid(physical=False, full=False)

    rotation_op = Rotate(angle, coordinate_grid, dtype=class_avg.dtype)
    shift_op = PhaseShiftFFT(offset=shift, frequency_grid=frequency_grid)

    transf_class_avg = rotation_op.mv(class_avg)
    transf_class_avg = mask_operator(transf_class_avg)
    transf_class_avg = cxim.irfftn(shift_op.mv(cxim.rfftn(transf_class_avg)))
    return jnp.sum((image - transf_class_avg) ** 2)


@eqx.filter_vmap(in_axes=(0, 0, 0, None, None, None, None))
def _compute_distance_batch_class(
    image: Float[Array, "y_dim x_dim"],
    angles: Float[Array, " n_classes"],
    shifts: Float[Array, "n_classes 2"],
    class_avgs: Float[Array, "n_classes y_dim x_dim"],
    image_config: BasicImageConfig,
    mask_operator: RealMask,
    n_classes_in_parallel: int,
) -> Float[Array, " n_classes"]:
    return filter_bmap(
        lambda x: _compute_distance(
            image,
            x[0],
            x[1],
            x[2],
            image_config,
            mask_operator,
        ),
        xs=(angles, shifts, class_avgs),
        batch_size=n_classes_in_parallel,
    )


@eqx.filter_jit
def _compute_lloyd_assignments(
    images: Float[Array, "n_images y_dim x_dim"],
    angles: Float[Array, "n_images n_classes"],
    shifts: Float[Array, "n_images n_classes 2"],
    class_avgs: Float[Array, "n_classes y_dim x_dim"],
    image_config: BasicImageConfig,
    mask_operator: RealMask,
    *,
    key: PRNGKeyArray | None = None,
    uncertainty: float = 0.0,
    n_images_in_parallel: int,
    n_classes_in_parallel: int,
) -> Int[Array, " n_images"]:
    distances = filter_bmap(
        lambda x: _compute_distance_batch_class(
            x[0],
            x[1],
            x[2],
            class_avgs,
            image_config,
            mask_operator,
            n_classes_in_parallel,
        ),
        xs=(images, angles, shifts),
        batch_size=n_images_in_parallel,
    )
    if key is None or uncertainty == 0.0:
        return jnp.argmin(distances, axis=1)
    # Soft assignment: normalize distances to [0, 1] per image, then divide by
    # uncertainty. This makes uncertainty dimensionless: ~0.1 is peaked (near
    # argmin), ~1 is moderate spread, >>1 is nearly uniform.
    d_min = distances.min(axis=1, keepdims=True)
    d_shifted = distances - d_min
    spread = d_shifted.max(axis=1, keepdims=True)
    safe_spread = jnp.where(spread > 1e-12, spread, 1.0)
    logits = -d_shifted / (safe_spread * uncertainty)
    return jr.categorical(key, logits)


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
        class_avgs_as_object, mask_operator, image_config, False, None
    )

    return class_averages, assignments, angles, shifts
