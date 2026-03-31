import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from cryojax.coordinates import make_coordinate_grid
from cryojax.jax_util import filter_bmap
from jaxtyping import Array, Float, Int, PRNGKeyArray
from tqdm import tqdm
import numpy as np

from ._assignments import HartiganClusterAssigner, LloydClusterAssigner
from ._centroids import MRAAveraging
from ._grid_search import AngleGridSearch
from ._mask import MaskOperator
from ._rotation_op import Rotate
from ._jax_util import _compute_mv


@eqx.filter_jit
@eqx.filter_vmap(in_axes=(0, None, None))
@eqx.filter_vmap(in_axes=(None, 0, None))
def search_for_best_angle(target_image, ref_image, angle_grid_search):
    return angle_grid_search.search(target_image, ref_image)


################## Modules #############################
class AbstractMRA(eqx.Module):
    max_iters: eqx.AbstractVar[int]
    batch_size_per_class: eqx.AbstractVar[int]
    n_clusters: eqx.AbstractVar[int]
    angle_grid_search: AngleGridSearch

    def fit(
        self,
        key: PRNGKeyArray,
        images: Float[Array, "n_images y_dim x_dim"],
        mask_operator: MaskOperator,
        *,
        n_images_in_parallel: int = 1,
    ):
        raise NotImplementedError


class LloydMRA(AbstractMRA):
    max_iters: int
    batch_size_per_class: int
    n_clusters: int
    angle_grid_search: AngleGridSearch

    def __init__(
        self,
        max_iters: int,
        batch_size_per_class: int,
        n_clusters: int,
        angle_grid_search: AngleGridSearch,
    ):
        self.max_iters = max_iters
        self.batch_size_per_class = batch_size_per_class
        self.n_clusters = n_clusters
        self.angle_grid_search = angle_grid_search

    def fit(
        self,
        key: PRNGKeyArray,
        images: Float[Array, "n_images y_dim x_dim"],
        mask_operator: MaskOperator,
        *,
        n_images_in_parallel: int = 1,
    ):
        key_data, key_init = jr.split(key)
        coordinate_grid = make_coordinate_grid(images.shape[-2:], grid_spacing=1.0)

        subset_size = self.n_clusters * self.batch_size_per_class
        if subset_size < images.shape[0]:
            images_subset = jr.choice(
                key_init,
                images,
                (subset_size,),
                replace=False,
            )
        else:
            images_subset = images

        lloyd_assigner = LloydClusterAssigner(
            coordinate_grid=coordinate_grid,
            mask_operator=mask_operator,
        )
        kmeans_center = MRAAveraging(
            n_clusters=self.n_clusters,
            coordinate_grid=coordinate_grid,
            mask_operator=mask_operator,
        )

        # initial_centroids = compute_random_initial_classes(
        #     key_init,
        #     images_subset,
        #     self.n_clusters,
        #     kmeans_center,
        #     n_images_in_parallel=n_images_in_parallel,
        # )

        # initial_centroids = jr.choice(
        #     key_init, images_subset, (self.n_clusters,), replace=False
        # )
        initial_centroids = kmeans_plusplus_init(
            images_subset,
            self.n_clusters,
            key_init,
            self.angle_grid_search,
            coordinate_grid=coordinate_grid,
            n_images_in_parallel=n_images_in_parallel,
        )

        angles = filter_bmap(
            lambda x: search_for_best_angle(x, initial_centroids, self.angle_grid_search),
            xs=images_subset,
            batch_size=n_images_in_parallel,
        )

        centers, assignments, n_iters = run_mra_lloyd_kmeans(
            images_subset,
            angles,
            initial_centroids,
            lloyd_assigner,
            kmeans_center,
            max_iters=self.max_iters,
            angle_grid_search=self.angle_grid_search,
            n_images_in_parallel=n_images_in_parallel,
        )

        centers, assignments = _compute_final_classes(
            images,
            centers,
            assignments,
            lloyd_assigner,
            kmeans_center,
            max_iters=self.max_iters,
            angle_grid_search=self.angle_grid_search,
            n_images_in_parallel=n_images_in_parallel,
        )

        return centers, assignments, n_iters


class HartiganMRA(AbstractMRA):
    max_iters: int
    batch_size_per_class: int
    n_clusters: int
    angle_grid_search: AngleGridSearch

    def __init__(
        self,
        max_iters: int,
        batch_size_per_class: int,
        n_clusters: int,
        angle_grid_search: AngleGridSearch,
    ):
        self.max_iters = max_iters
        self.batch_size_per_class = batch_size_per_class
        self.n_clusters = n_clusters
        self.angle_grid_search = angle_grid_search

    def fit(
        self,
        key: PRNGKeyArray,
        images: Float[Array, "n_images y_dim x_dim"],
        mask_operator: MaskOperator,
        *,
        n_images_in_parallel: int = 1,
    ):
        # Load
        key_data, key_init = jr.split(key)
        coordinate_grid = make_coordinate_grid(images.shape[-2:], grid_spacing=1.0)

        subset_size = self.n_clusters * self.batch_size_per_class
        if subset_size < images.shape[0]:
            images_subset = jr.choice(
                key_init,
                images,
                (subset_size,),
                replace=False,
            )
        else:
            images_subset = images

        lloyd_assigner = LloydClusterAssigner(
            coordinate_grid=coordinate_grid,
            mask_operator=mask_operator,
        )
        hart_assigner = HartiganClusterAssigner(
            coordinate_grid=coordinate_grid,
            mask_operator=mask_operator,
        )
        kmeans_center = MRAAveraging(
            n_clusters=self.n_clusters,
            coordinate_grid=coordinate_grid,
            mask_operator=mask_operator,
        )

        # initial_centroids = jr.choice(
        #     key_init, images_subset, (self.n_clusters,), replace=False
        # )

        # initial_centroids = compute_random_initial_classes(
        #     key_init,
        #     images_subset,
        #     self.n_clusters,
        #     kmeans_center,
        #     n_images_in_parallel=n_images_in_parallel,
        # )

        initial_centroids = kmeans_plusplus_init(
            images_subset,
            self.n_clusters,
            key_init,
            self.angle_grid_search,
            coordinate_grid=coordinate_grid,
            n_images_in_parallel=n_images_in_parallel,
        )

        angles = filter_bmap(
            lambda x: search_for_best_angle(x, initial_centroids, self.angle_grid_search),
            xs=images_subset,
            batch_size=n_images_in_parallel,
        )

        centers, assignments, n_iters = run_mra_hartigan_kmeans(
            images_subset,
            angles,
            initial_centroids,
            lloyd_assigner,
            hart_assigner,
            kmeans_center,
            max_iters=self.max_iters,
            angle_grid_search=self.angle_grid_search,
            n_images_in_parallel=n_images_in_parallel,
        )

        centers, assignments = _compute_final_classes(
            images,
            centers,
            assignments,
            lloyd_assigner,
            kmeans_center,
            max_iters=self.max_iters,
            angle_grid_search=self.angle_grid_search,
            n_images_in_parallel=n_images_in_parallel,
        )

        return centers, assignments, n_iters


#### Initializer ####


def rotation_aware_distance(
    image: Float[Array, "y_dim x_dim"],
    centroid: Float[Array, "y_dim x_dim"],
    angle_grid_search: AngleGridSearch,
) -> Float[Array, ""]:
    """
    Compute the minimum distance between an image and a centroid
    over all in-plane rotations.
    """
    angle = angle_grid_search.search(image, centroid)
    rotation_op = Rotate(angle, angle_grid_search.coordinate_grid, dtype=image.dtype)
    rotated_image = rotation_op.mv(image)
    return jnp.sum((rotated_image - centroid) ** 2)


def kmeans_plusplus_init(
    images: Float[Array, "n_images y_dim x_dim"],
    k: int,
    key: PRNGKeyArray,
    angle_grid_search: AngleGridSearch,
    coordinate_grid: Float[Array, "y_dim x_dim 2"],
    *,
    n_images_in_parallel: int = 1,
) -> Float[Array, "k y_dim x_dim"]:
    """
    K-Means++ initialization with rotation-aware distances.

    Args:
        images:            Array of shape (n, ...) containing n images.
        k:                 Number of clusters / centroids to initialize.
        key:               JAX random key.
        angle_grid_search: AngleGridSearch instance used to find the best
                           in-plane rotation between two images.

    Returns:
        centroids: Array of shape (k, ...) with the initial centroids.
    """
    @eqx.filter_jit
    @eqx.filter_vmap(in_axes=(0, 0, None))
    @eqx.filter_vmap(in_axes=(None, 0, 0))
    def _compute_distance(image, angle, centroid):
        #diff_image = image - mask_operator(_compute_mv(angle, centroid, coordinate_grid))

        rotated_centroid = _compute_mv(angle, centroid, coordinate_grid)
        num = jnp.abs(jnp.sum(image * rotated_centroid))
        denom = jnp.linalg.norm(image) * jnp.linalg.norm(rotated_centroid)
        return 1 - num / denom
    n = images.shape[0]

    # --- Step 1: pick first centroid uniformly at random ---
    key, subkey = jr.split(key)
    first_idx = jr.randint(subkey, shape=(), minval=0, maxval=n)
    # Work in numpy for indexing flexibility; convert back to jnp when needed
    first_idx = int(first_idx)

    centroids = [images[first_idx]]

    # --- Steps 2..k: pick each subsequent centroid via D^2 weighting ---
    for _ in range(1, k):
        current_centroids = centroids  # list of already-chosen centroids
        angles = filter_bmap(
            lambda x: search_for_best_angle(
                x, jnp.stack(current_centroids), angle_grid_search
            ),
            xs=images,
            batch_size=n_images_in_parallel,
        )
        distances = filter_bmap(
            lambda x: _compute_distance(x[0], x[1], jnp.stack(current_centroids)),
            xs=(images, angles),
            batch_size=n_images_in_parallel,
        )
        min_distances = jnp.min(distances, axis=1)

        # Convert D^2 values to a probability distribution
        probabilities = min_distances**2  # D^2 weighting
        probabilities /= probabilities.sum()  # normalise

        # Sample one new centroid index proportionally to D^2
        key, subkey = jr.split(key)
        new_idx = jr.choice(
            subkey,
            a=n,
            shape=(),
            replace=False,
            p=jnp.array(probabilities),
        )
        centroids.append(images[int(new_idx)])

    return jnp.stack(centroids, axis=0)


def compute_random_initial_classes(
    key: PRNGKeyArray,
    images: Float[Array, "n_images y_dim x_dim"],
    n_clusters: int,
    kmeans_averager: MRAAveraging,
    *,
    n_images_in_parallel: int = 1,
):
    key_assign, key_angles = jr.split(key)
    random_assignments = jr.randint(
        key_assign, shape=(images.shape[0],), minval=0, maxval=n_clusters
    )
    random_angles = jr.uniform(key_angles, shape=(images.shape[0],), minval=0, maxval=360)
    random_angles = jnp.repeat(random_angles[:, None], n_clusters, axis=1)
    centroids, _ = kmeans_averager(
        images,
        random_angles,
        random_assignments,
        n_images_in_parallel=n_images_in_parallel,
    )
    return centroids


# ################# Clustering Algorithms ########################


def run_mra_lloyd_kmeans(
    images: Float[Array, "n_images y_dim x_dim"],
    angles: Float[Array, "n_images n_centroids"],
    initial_centroids: Float[Array, "n_centroids y_dim x_dim"],
    lloyd_assigner: LloydClusterAssigner,
    kmeans_center: MRAAveraging,
    max_iters=100,
    angle_grid_search=None,
    *,
    n_images_in_parallel=1,
) -> tuple[Float[Array, "n_centroids y_dim x_dim"], Int[Array, " n_images"], int]:
    centroids = initial_centroids.copy()
    # centroids = kmeans_center.mask_operator(centroids)

    assignments = lloyd_assigner(
        images,
        angles,
        centroids,
        n_images_in_parallel=n_images_in_parallel,
    )
    old_assignments = assignments.copy()
    n_iters = 0

    for _ in tqdm(range(max_iters)):
        n_iters += 1
        centroids, _ = kmeans_center(
            images,
            angles,
            assignments,
            n_images_in_parallel=n_images_in_parallel,
        )

        if angle_grid_search is not None:
            angles = filter_bmap(
                lambda x: search_for_best_angle(x, centroids, angle_grid_search),
                xs=images,
                batch_size=n_images_in_parallel,
            )

        assignments = lloyd_assigner(
            images,
            angles,
            centroids,
            n_images_in_parallel=n_images_in_parallel,
        )

        if jnp.all(assignments == old_assignments):
            break
        old_assignments = assignments.copy()
    return centroids, assignments, n_iters


def run_mra_hartigan_kmeans(
    images: Float[Array, "n_images y_dim x_dim"],
    angles: Float[Array, "n_images n_centroids"],
    initial_centroids: Float[Array, "n_centroids y_dim x_dim"],
    lloyd_assigner: LloydClusterAssigner,
    hart_assigner: HartiganClusterAssigner,
    kmeans_center: MRAAveraging,
    max_iters=100,
    angle_grid_search=None,
    *,
    n_images_in_parallel=1,
) -> tuple[Float[Array, "n_centroids y_dim x_dim"], Int[Array, " n_images"], int]:
    centroids = initial_centroids.copy()
    # centroids = kmeans_center.mask_operator(centroids)

    assignments = lloyd_assigner(
        images,
        angles,
        centroids,
        n_images_in_parallel=n_images_in_parallel,
    )
    old_assignments = assignments.copy()
    old_old_assignments = assignments.copy()
    n_iters = 0

    for i in tqdm(range(max_iters)):
        n_iters += 1
        centroids, accum_denom_weights = kmeans_center(
            images,
            angles,
            assignments,
            n_images_in_parallel=n_images_in_parallel,
        )

        if angle_grid_search is not None:
            angles = filter_bmap(
                lambda x: search_for_best_angle(x, centroids, angle_grid_search),
                xs=images,
                batch_size=n_images_in_parallel,
            )

        assignments = hart_assigner(
            images,
            angles,
            centroids,
            accum_denom_weights,
            assignments,
            n_images_in_parallel=n_images_in_parallel,
        )

        if jnp.all(assignments == old_assignments):
            break
        if i > 1 and jnp.all(assignments == old_old_assignments):
            break
        old_old_assignments = old_assignments.copy()
        old_assignments = assignments.copy()
    return centroids, assignments, n_iters


def _compute_final_classes(
    images,
    centers,
    assignments,
    loyd_assigner: LloydClusterAssigner,
    kmeans_center: MRAAveraging,
    max_iters=100,
    angle_grid_search=None,
    *,
    n_images_in_parallel=1,
):
    angles = filter_bmap(
        lambda x: search_for_best_angle(x, centers, angle_grid_search),
        xs=images,
        batch_size=n_images_in_parallel,
    )

    assignments = loyd_assigner(
        images,
        angles,
        centers,
        n_images_in_parallel=n_images_in_parallel,
    )

    centroids, _ = kmeans_center(
        images,
        angles,
        assignments,
        n_images_in_parallel=n_images_in_parallel,
    )

    return centroids, assignments
