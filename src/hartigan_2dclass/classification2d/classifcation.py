from typing import Literal, Optional
from typing_extensions import override

import numpy as np
import jax.numpy as jnp
import jax.random as jr
import jax
import equinox as eqx
from jaxtyping import Array, Complex, Float, Int, PRNGKeyArray
from tqdm import tqdm


import cryojax.simulator as cxs
from cryospax import RelionParticleDataset
import cryojax.ndimage as cxim
from cryojax.jax_util import filter_bmap

from ._grid_search import RotateFFT, AngleGridSearch
from ._mask import MaskOperator
from ._assignments import LloydClusterAssigner, HartiganClusterAssigner
from ._centroids import CryoEMDataAveraging


@eqx.filter_jit
@eqx.filter_vmap(in_axes=(0, None, None))
@eqx.filter_vmap(in_axes=(None, 0, None))
def search_for_best_angle(target_image, ref_image, angle_grid_search):
    return angle_grid_search.search(target_image, ref_image)


################## Modules #############################
class Abstract2DClassification(eqx.Module):
    max_iters: eqx.AbstractVar[int]
    batch_size_per_class: eqx.AbstractVar[int]
    n_clusters: eqx.AbstractVar[int]
    angle_grid_search: Optional[AngleGridSearch] = None

    def fit(
        self,
        key: PRNGKeyArray,
        relion_dataset: RelionParticleDataset,
        mask_op: MaskOperator,
        initial_centroids: Complex[Array, "n_clusters y_dim x_dim"] | None = None,
        *,
        n_images_in_parallel: int = 1,
    ):
        raise NotImplementedError


class Lloyd2DClassification(Abstract2DClassification):
    max_iters: int
    batch_size_per_class: int
    n_clusters: int
    angle_grid_search: Optional[AngleGridSearch]

    def __init__(
        self,
        max_iters: int,
        batch_size_per_class: int,
        n_clusters: int,
        angle_grid_search: Optional[AngleGridSearch] = None,
    ):
        self.max_iters = max_iters
        self.batch_size_per_class = batch_size_per_class
        self.n_clusters = n_clusters
        self.angle_grid_search = angle_grid_search

    def fit(
        self,
        key: PRNGKeyArray,
        relion_dataset: RelionParticleDataset,
        mask_op: MaskOperator,
        initial_centroids: Complex[Array, "n_clusters y_dim x_dim"] | None = None,
        *,
        n_images_in_parallel: int = 1,
    ):
        # Load
        key_data, key_init = jr.split(key)
        n_images = len(relion_dataset)
        stack_indices = np.array(
            jr.choice(
                key_data,
                n_images,
                (self.batch_size_per_class * self.n_clusters,),
                replace=False,
            )
        )

        print(f"Loading {len(stack_indices)} images out of {n_images} for clustering...")
        images_fft, ctfs, frequency_grid, angles = _load_data(
            relion_dataset,
            stack_indices,
            loads_angles=True if self.angle_grid_search is None else False,
        )

        if initial_centroids is None:
            initial_centroids = jr.choice(
                key_init, images_fft, (self.n_clusters,), replace=False
            )

        if self.angle_grid_search is not None:
            angles = filter_bmap(
                lambda x: search_for_best_angle(
                    x, initial_centroids, self.angle_grid_search
                ),
                xs=images_fft,
                batch_size=n_images_in_parallel,
            )

        else:
            angles = jnp.repeat(angles[:, None], repeats=self.n_clusters, axis=1)

        lloyd_assigner = LloydClusterAssigner(
            frequency_grid=frequency_grid,
            mask_op=mask_op,
        )
        kmeans_center = CryoEMDataAveraging(
            n_clusters=self.n_clusters,
            frequency_grid=frequency_grid,
            mask_operator=mask_op,
        )

        centers, assignments, n_iters = run_2dclass_lloyd_kmeans(
            images_fft,
            angles,
            ctfs,
            initial_centroids,
            lloyd_assigner,
            kmeans_center,
            max_iters=self.max_iters,
            angle_grid_search=self.angle_grid_search,
            n_images_in_parallel=n_images_in_parallel,
        )

        centers, assignments = _compute_final_classes(
            relion_dataset,
            centers,
            assignments,
            lloyd_assigner,
            kmeans_center,
            max_iters=self.max_iters,
            angle_grid_search=self.angle_grid_search,
            n_images_in_parallel=n_images_in_parallel,
        )

        return centers, assignments, n_iters


class Hartigan2DClassification(Abstract2DClassification):
    max_iters: int
    batch_size_per_class: int
    n_clusters: int
    angle_grid_search: Optional[AngleGridSearch]

    def __init__(
        self,
        max_iters: int,
        batch_size_per_class: int,
        n_clusters: int,
        angle_grid_search: Optional[AngleGridSearch] = None,
    ):
        self.max_iters = max_iters
        self.batch_size_per_class = batch_size_per_class
        self.n_clusters = n_clusters
        self.angle_grid_search = angle_grid_search

    def fit(
        self,
        key: PRNGKeyArray,
        relion_dataset: RelionParticleDataset,
        mask_op: MaskOperator,
        initial_centroids: Complex[Array, "n_clusters y_dim x_dim"] | None = None,
        *,
        n_images_in_parallel: int = 1,
    ):
        # Load
        key_data, key_init = jr.split(key)
        n_images = len(relion_dataset)
        stack_indices = np.array(
            jr.choice(
                key_data,
                n_images,
                (self.batch_size_per_class * self.n_clusters,),
                replace=False,
            )
        )

        print(f"Loading {len(stack_indices)} images out of {n_images} for clustering...")

        images_fft, ctfs, frequency_grid, angles = _load_data(
            relion_dataset,
            stack_indices,
            loads_angles=True if self.angle_grid_search is None else False,
        )

        if initial_centroids is None:
            initial_centroids = jr.choice(
                key_init, images_fft, (self.n_clusters,), replace=False
            )

        if self.angle_grid_search is not None:
            angles = filter_bmap(
                lambda x: search_for_best_angle(
                    x, initial_centroids, self.angle_grid_search
                ),
                xs=images_fft,
                batch_size=n_images_in_parallel,
            )

        else:
            angles = jnp.repeat(angles[:, None], repeats=self.n_clusters, axis=1)

        lloyd_assigner = LloydClusterAssigner(
            frequency_grid=frequency_grid,
            mask_op=mask_op,
        )
        hart_assigner = HartiganClusterAssigner(
            frequency_grid=frequency_grid,
            mask_op=mask_op,
        )
        kmeans_center = CryoEMDataAveraging(
            n_clusters=self.n_clusters,
            frequency_grid=frequency_grid,
            mask_operator=mask_op,
        )

        centers, assignments, n_iters = run_2dclass_hartigan_kmeans(
            images_fft,
            angles,
            ctfs,
            initial_centroids,
            lloyd_assigner,
            hart_assigner,
            kmeans_center,
            max_iters=self.max_iters,
            angle_grid_search=self.angle_grid_search,
            n_images_in_parallel=n_images_in_parallel,
        )

        centers, assignments = _compute_final_classes(
            relion_dataset,
            centers,
            assignments,
            lloyd_assigner,
            kmeans_center,
            max_iters=self.max_iters,
            angle_grid_search=self.angle_grid_search,
            n_images_in_parallel=n_images_in_parallel,
        )

        return centers, assignments, n_iters


def _load_data(relion_dataset: RelionParticleDataset, indices=None, loads_angles=False):
    relion_dataset.parameter_file.broadcasts_image_config = False
    if indices is None:
        relion_stack = relion_dataset[:]
    else:
        relion_stack = relion_dataset[indices]

    assert relion_stack["parameters"] is not None, "Relion dataset must load parameters."
    assert relion_stack["images"] is not None, "Relion dataset must load images."

    images_fft = cxim.fftn(relion_stack["images"], axes=(-2, -1))
    image_config = relion_stack["parameters"]["image_config"]
    frequency_grid = image_config.get_frequency_grid(physical=False, full=True)
    ctfs = _compute_ctfs(relion_stack["parameters"]["transfer_theory"], image_config)

    if loads_angles:
        angles = relion_stack["parameters"]["pose"].psi_angle

    else:
        angles = None
    return images_fft, ctfs, frequency_grid, angles


# ################# Clustering Algorithms ########################


def run_2dclass_lloyd_kmeans(
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    angles: Float[Array, "n_images n_centroids"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    initial_centroids: Complex[Array, "n_centroids y_dim x_dim"],
    lloyd_assigner: LloydClusterAssigner,
    kmeans_center: CryoEMDataAveraging,
    max_iters=100,
    angle_grid_search=None,
    *,
    n_images_in_parallel=1,
) -> tuple[Complex[Array, "n_centroids y_dim x_dim"], Int[Array, " n_images"], int]:
    centroids = initial_centroids.copy()
    centroids = kmeans_center.mask_operator(centroids)

    assignments = lloyd_assigner(
        images_fft,
        angles,
        ctfs,
        centroids,
        n_images_in_parallel=n_images_in_parallel,
    )
    old_assignments = assignments.copy()
    n_iters = 0

    for _ in tqdm(range(max_iters)):
        n_iters += 1
        centroids, _ = kmeans_center(
            images_fft,
            angles,
            ctfs,
            assignments,
            n_images_in_parallel=n_images_in_parallel,
        )

        if angle_grid_search is not None:
            angles = filter_bmap(
                lambda x: search_for_best_angle(x, centroids, angle_grid_search),
                xs=images_fft,
                batch_size=n_images_in_parallel,
            )

        assignments = lloyd_assigner(
            images_fft,
            angles,
            ctfs,
            centroids,
            n_images_in_parallel=n_images_in_parallel,
        )

        if jnp.all(assignments == old_assignments):
            break
        old_assignments = assignments.copy()
    return centroids, assignments, n_iters


def run_2dclass_hartigan_kmeans(
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    angles: Float[Array, "n_images n_centroids"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    initial_centroids: Complex[Array, "n_centroids y_dim x_dim"],
    lloyd_assigner: LloydClusterAssigner,
    hart_assigner: HartiganClusterAssigner,
    kmeans_center: CryoEMDataAveraging,
    max_iters=100,
    angle_grid_search=None,
    *,
    n_images_in_parallel=1,
) -> tuple[Complex[Array, "n_centroids y_dim x_dim"], Int[Array, " n_images"], int]:
    centroids = initial_centroids.copy()
    centroids = kmeans_center.mask_operator(centroids)

    assignments = lloyd_assigner(
        images_fft,
        angles,
        ctfs,
        centroids,
        n_images_in_parallel=n_images_in_parallel,
    )
    old_assignments = assignments.copy()
    old_old_assignments = assignments.copy()
    n_iters = 0

    for i in tqdm(range(max_iters)):
        n_iters += 1
        centroids, accum_adj_ctfs2 = kmeans_center(
            images_fft,
            angles,
            ctfs,
            assignments,
            n_images_in_parallel=n_images_in_parallel,
        )

        if angle_grid_search is not None:
            angles = filter_bmap(
                lambda x: search_for_best_angle(x, centroids, angle_grid_search),
                xs=images_fft,
                batch_size=n_images_in_parallel,
            )

        assignments = hart_assigner(
            images_fft,
            angles,
            ctfs,
            centroids,
            accum_adj_ctfs2,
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


# def run_2dclass_hartigan_kmeans(
#     images,
#     angles,
#     ctfs,
#     init_centroids,
#     frequency_grid,
#     mask_op,
#     max_iters=100,
#     estimates_angles=False,
#     angle_grid_search=None,
# ):
#     if estimates_angles and angle_grid_search is None:
#         raise ValueError(
#             "angle_grid_search must be provided if estimates_angles is True."
#         )

#     #### Initialize ####
#     centroids = mask_op(init_centroids.copy())
#     assignments = compute_lloyd_assignments(
#         images, angles, ctfs, centroids, frequency_grid, mask_op
#     )
#     old_assignments = assignments.copy()
#     old_old_assignments = assignments.copy()
#     n_iters = 0

#     for i in tqdm(range(max_iters)):
#         n_iters += 1
#         centroids, accum_adj_ctfs2 = compute_centroids(
#             images,
#             angles,
#             ctfs,
#             assignments,
#             centroids.shape[0],
#             frequency_grid,
#             mask_op,
#         )

#         if estimates_angles:
#             angles = filter_bmap(
#                 lambda x: search_for_best_angle(x, centroids, angle_grid_search),
#                 xs=images,
#                 batch_size=100,
#             )

#         assignments = compute_assignments_hartigan(
#             images,
#             angles,
#             ctfs,
#             centroids,
#             accum_adj_ctfs2,
#             assignments,
#             centroids.shape[0],
#             frequency_grid,
#             mask_op,
#         )

#         if jnp.all(assignments == old_assignments):
#             break
#         if i > 1 and jnp.all(assignments == old_old_assignments):
#             break
#         old_old_assignments = old_assignments.copy()
#         old_assignments = assignments.copy()
#     return centroids, assignments, n_iters


@eqx.filter_vmap(in_axes=(eqx.if_array(0), None))
def _compute_ctfs(
    transfer_theory: cxs.ContrastTransferTheory, image_config: cxs.BasicImageConfig
) -> Float[Array, "y_dim x_dim"]:
    frequency_grid = image_config.get_frequency_grid(physical=True, full=True)
    return transfer_theory.ctf(
        frequency_grid,
        wavelength_in_angstroms=image_config.wavelength_in_angstroms,
        phase_shift=transfer_theory.phase_shift,
        amplitude_contrast_ratio=transfer_theory.amplitude_contrast_ratio,
        outputs_exp=False,
    )


def _compute_final_classes(
    relion_dataset,
    centers,
    assignments,
    loyd_assigner: LloydClusterAssigner,
    kmeans_center: CryoEMDataAveraging,
    max_iters=100,
    angle_grid_search=None,
    *,
    n_images_in_parallel=1,
):
    images_fft, ctfs, frequency_grid, angles = _load_data(
        relion_dataset,
        indices=None,
        loads_angles=True if angle_grid_search is None else False,
    )

    if angle_grid_search is not None:
        angles = filter_bmap(
            lambda x: search_for_best_angle(x, centers, angle_grid_search),
            xs=images_fft,
            batch_size=n_images_in_parallel,
        )
    else:
        angles = jnp.repeat(angles[:, None], repeats=centers.shape[0], axis=1)

    assignments = loyd_assigner(
        images_fft,
        angles,
        ctfs,
        centers,
        n_images_in_parallel=n_images_in_parallel,
    )

    centroids, _ = kmeans_center(
        images_fft,
        angles,
        ctfs,
        assignments,
        n_images_in_parallel=n_images_in_parallel,
    )

    return centroids, assignments
