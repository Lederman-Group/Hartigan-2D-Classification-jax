from typing import Literal, Optional
from typing_extensions import override
import abc

import jax.numpy as jnp
import jax.random as jr
import jax
import equinox as eqx
from jaxtyping import Array, Complex, Float, Int
import matplotlib.pyplot as plt
from tqdm import tqdm
import sklearn.metrics as sk_metrics

import cryojax.simulator as cxs
from cryojax.dataset import RelionParticleParameterFile, RelionParticleDataset
import cryojax.ndimage as cxim
from cryojax.jax_util import filter_bmap

from ._grid_search import RotateFFT, AngleGridSearch


@eqx.filter_jit
@eqx.filter_vmap(in_axes=(0, None, None))
@eqx.filter_vmap(in_axes=(None, 0, None))
def search_for_best_angle(target_image, ref_image, angle_grid_search):
    return angle_grid_search.search(target_image, ref_image)


################## Modules #############################


class Class2D:
    def __init__(
        self,
        clustering_method: Literal["Lloyd", "Hartigan"] = "Hartigan",
        max_iters: int = 50,
    ):
        assert clustering_method in [
            "Lloyd",
            "Hartigan",
        ], f"clustering_method {clustering_method} not recognized."
        assert max_iters > 0, "max_iters must be positive."

        self.clustering_method = clustering_method
        self.max_iters = max_iters

    def fit(
        self,
        key,
        n_clusters: int,
        relion_dataset: RelionParticleDataset,
        mask_op,
        batch_size_per_class: int = 100,
        estimates_angles: bool = False,
        initial_centroids=None,
    ):

        key_data, key_init = jr.split(key)
        n_images = len(relion_dataset)
        stack_indices = jr.choice(key_data, n_images, (n_images,), replace=False)

        relion_stack = relion_dataset[stack_indices]
        assert relion_stack["parameters"] is not None, (
            "Relion dataset must load parameters."
        )
        assert relion_stack["images"] is not None, "Relion dataset must load images."

        images = cxim.fftn(relion_stack["images"], axes=(-2, -1))
        image_config = relion_dataset[0]["parameters"][
            "image_config"
        ]
        frequency_grid = image_config.get_frequency_grid(physical=False, full=True)
        ctfs = _compute_ctf(relion_stack["parameters"])

        if initial_centroids is None:
            initial_centroids = jr.choice(key_init, images, (n_clusters,), replace=False)

        if estimates_angles:
            angle_grid_search = AngleGridSearch(
                image_config=image_config,
                mask=mask_op.mask,
            )
            angles = filter_bmap(
                lambda x: search_for_best_angle(
                    x, initial_centroids, angle_grid_search
                ),
                xs=images,
                batch_size=100,
            )

        else:
            angle_grid_search = None
            angles = relion_stack["parameters"]["pose"].psi_angle
            angles = jnp.repeat(angles[:, None], repeats=n_clusters, axis=1)

        if self.clustering_method == "Lloyd":
            centroids, assignments, n_iters = run_2dclass_lloyd_kmeans(
                images,
                angles,
                ctfs,
                initial_centroids,
                frequency_grid,
                mask_op=mask_op,
                max_iters=self.max_iters,
                estimates_angles=estimates_angles,
                angle_grid_search=angle_grid_search,
            )
        else:
            centroids, assignments, n_iters = run_2dclass_hartigan_kmeans(
                images,
                angles,
                ctfs,
                initial_centroids,
                frequency_grid,
                mask_op=mask_op,
                max_iters=self.max_iters,
                estimates_angles=estimates_angles,
                angle_grid_search=angle_grid_search,
            )

        # do a full pass over the data
        relion_stack = relion_dataset[:]
        images = cxim.fftn(relion_stack["images"], axes=(-2, -1))
        ctfs = _compute_ctf(relion_stack["parameters"])
        if estimates_angles:
            angles = filter_bmap(
                lambda x: search_for_best_angle(x, centroids, angle_grid_search),
                xs=images,
                batch_size=100,
            )
        else:
            angles = relion_stack["parameters"]["pose"].psi_angle
            angles = jnp.repeat(angles[:, None], repeats=n_clusters, axis=1)

        assignments = compute_lloyd_assignments(
            images, angles, ctfs, centroids, frequency_grid, mask_op
        )
        centroids = compute_centroids(
            images, angles, ctfs, assignments, n_clusters, frequency_grid, mask_op
        )[0]
        centroids = mask_op(centroids)

        return centroids, assignments, n_iters


################# Clustering Algorithms ########################


def run_2dclass_lloyd_kmeans(
    images,
    angles,
    ctfs,
    init_centroids,
    frequency_grid,
    mask_op,
    max_iters=100,
    estimates_angles=False,
    angle_grid_search=None,
):
    if estimates_angles and angle_grid_search is None:
        raise ValueError(
            "angle_grid_search must be provided if estimates_angles is True."
        )

    #### Pre-Compute ####
    centroids = init_centroids.copy()
    centroids = mask_op(centroids)

    assignments = compute_lloyd_assignments(
        images, angles, ctfs, centroids, frequency_grid, mask_op
    )
    old_assignments = assignments.copy()
    n_iters = 0

    for _ in tqdm(range(max_iters)):
        n_iters += 1
        centroids, _ = compute_centroids(
            images,
            angles,
            ctfs,
            assignments,
            centroids.shape[0],
            frequency_grid,
            mask_op=mask_op,
        )

        if estimates_angles:
            angles = filter_bmap(
                lambda x: search_for_best_angle(x, centroids, angle_grid_search),
                xs=images,
                batch_size=100,
            )
        assignments = compute_lloyd_assignments(
            images, angles, ctfs, centroids, frequency_grid, mask_op
        )

        if jnp.all(assignments == old_assignments):
            break
        old_assignments = assignments.copy()
    return centroids, assignments, n_iters


def run_2dclass_hartigan_kmeans(
    images,
    angles,
    ctfs,
    init_centroids,
    frequency_grid,
    mask_op,
    max_iters=100,
    estimates_angles=False,
    angle_grid_search=None,
):
    if estimates_angles and angle_grid_search is None:
        raise ValueError(
            "angle_grid_search must be provided if estimates_angles is True."
        )

    #### Initialize ####
    centroids = mask_op(init_centroids.copy())
    assignments = compute_lloyd_assignments(
        images, angles, ctfs, centroids, frequency_grid, mask_op
    )
    old_assignments = assignments.copy()
    old_old_assignments = assignments.copy()
    n_iters = 0

    for i in tqdm(range(max_iters)):
        n_iters += 1
        centroids, accum_adj_ctfs2 = compute_centroids(
            images,
            angles,
            ctfs,
            assignments,
            centroids.shape[0],
            frequency_grid,
            mask_op,
        )

        if estimates_angles:
            angles = filter_bmap(
                lambda x: search_for_best_angle(x, centroids, angle_grid_search),
                xs=images,
                batch_size=100,
            )

        assignments = compute_assignments_hartigan(
            images,
            angles,
            ctfs,
            centroids,
            accum_adj_ctfs2,
            assignments,
            centroids.shape[0],
            frequency_grid,
            mask_op,
        )

        if jnp.all(assignments == old_assignments):
            break
        if i > 1 and jnp.all(assignments == old_old_assignments):
            break
        old_old_assignments = old_assignments.copy()
        old_assignments = assignments.copy()
    return centroids, assignments, n_iters


################# Hartigan Utils ############################
def _compute_hartigan_score_single(
    image,
    angle,
    ctf,
    centroid,
    centroid_idx,
    cluster_population,
    assignment,
    accum_adj_ctf2,
    frequency_grid,
    mask_op,
):
    # sign = 1.0 if centroid_idx != assignment else -1.0
    sign = jax.lax.cond(
        centroid_idx != assignment,
        lambda _: 1.0,
        lambda _: -1.0,
        operand=None,
    )
    adj_ctf2 = _compute_adj_mv(angle, jnp.abs(mask_op(ctf)) ** 2, frequency_grid)

    # Instantiate rotation operator to avoid recompiling multiple times
    rotation_op = RotateFFT(angle, frequency_grid, dtype=image.dtype)

    ### Option 1: works without mask
    # perturbed_centroid = (
    #     accum_adj_ctf2 * centroid
    #     + sign * rotation_op.adj_mv(ctf * image)
    # )
    # perturbed_centroid_den = accum_adj_ctf2 + sign * adj_ctf2
    # perturbed_centroid = jnp.where(
    #     jnp.isclose(jnp.abs(perturbed_centroid_den), 0.0),
    #     0.0,
    #     perturbed_centroid / perturbed_centroid_den,
    # )

    # perturbation = (rotation_op.adj_mv(ctf * image) - adj_ctf2 * centroid) / (
    #     accum_adj_ctf2 + sign * adj_ctf2 + 1e-6
    # )

    ##### Option 2 #####
    perturbation = rotation_op.adj_mv(ctf * mask_op(image)) - adj_ctf2 * centroid
    perturbation_den = accum_adj_ctf2 + sign * adj_ctf2
    perturbation = jnp.where(
        jnp.isclose(jnp.abs(perturbation_den), 0.0),
        0.0,
        perturbation / perturbation_den,
    )
    perturbed_centroid = centroid + sign * perturbation

    perturbation_norm = jnp.sum(
        jnp.abs(jnp.sqrt(accum_adj_ctf2) * (perturbed_centroid - centroid)) ** 2,
        axis=(-2, -1),
    )

    distance_to_perturbed = jnp.sum(
        jnp.abs(image - mask_op(ctf * rotation_op.mv(perturbed_centroid))) ** 2,
        axis=(-2, -1),
    )

    hartigan_score = distance_to_perturbed + sign * perturbation_norm
    return hartigan_score


@eqx.filter_vmap(in_axes=(0, 0, 0, None, None, None, 0, None, None, None))
@eqx.filter_vmap(in_axes=(None, 0, None, 0, 0, 0, None, 0, None, None))
def compute_hartigan_score(
    image,
    angle,
    ctf,
    centroid,
    centroid_idx,
    cluster_population,
    assignment,
    accum_adj_ctf2,
    frequency_grid,
    mask_op,
):
    return jax.lax.cond(
        jnp.logical_and(centroid_idx == assignment, cluster_population <= 1),
        lambda _: -1.0,
        lambda _: _compute_hartigan_score_single(
            image,
            angle,
            ctf,
            centroid,
            centroid_idx,
            cluster_population,
            assignment,
            accum_adj_ctf2,
            frequency_grid,
            mask_op,
        ),
        operand=None,
    )


@eqx.filter_jit
def compute_assignments_hartigan(
    images,
    angles,
    ctfs,
    centroids,
    accum_adj_ctfs2,
    assignments,
    n_clusters,
    frequency_grid,
    mask_op,
):
    print("compiling!")

    cluster_population = jnp.bincount(assignments, length=n_clusters)
    scores = filter_bmap(
        lambda x: compute_hartigan_score(
            x[0],
            x[1],
            x[2],
            centroids,
            jnp.arange(n_clusters),
            cluster_population,
            x[3],
            accum_adj_ctfs2,
            frequency_grid,
            mask_op,
        ),
        xs=(images, angles, ctfs, assignments),
        batch_size=100,
    )
    return jnp.argmin(scores, axis=1)


######################## Lloyd Utils###########################################


@eqx.filter_vmap(in_axes=(None, None, None, 0))
def _compute_centroid(adj_images, assignments, adj_ctfs2, cluster_idx):
    def _compute_mean():
        where_cluster = jnp.where(cluster_mask, True, False)[:, None, None]
        num = jnp.sum(
            adj_images,
            axis=0,
            where=where_cluster,
        )
        den = jnp.sum(
            adj_ctfs2,
            axis=0,
            where=where_cluster,
        )
        return num / (den + 1e-6), den

    cluster_mask = assignments == cluster_idx
    return jax.lax.cond(
        jnp.isclose(jnp.sum(cluster_mask), 0.0),
        lambda: (jnp.zeros_like(adj_images[0]), jnp.zeros_like(adj_ctfs2[0])),
        _compute_mean,
    )


@eqx.filter_jit
def compute_centroids(
    images, angles, ctfs, assignments, n_clusters, frequency_grid, mask_op
):
    assigned_angles = angles[jnp.arange(images.shape[0]), assignments]
    adj_images = _compute_adj_mv_batch(
        assigned_angles, ctfs * mask_op(images), frequency_grid
    )
    adj_ctfs2 = _compute_adj_mv_batch(
        assigned_angles, jnp.abs(mask_op(ctfs)) ** 2, frequency_grid
    )
    centroids, accum_adj_ctf2 = _compute_centroid(
        adj_images, assignments, adj_ctfs2, jnp.arange(n_clusters)
    )

    return centroids, accum_adj_ctf2


@eqx.filter_jit
def compute_lloyd_assignments(images, angles, ctfs, centroids, frequency_grid, mask_op):
    @eqx.filter_vmap(in_axes=(0, 0, 0, None))
    @eqx.filter_vmap(in_axes=(None, None, 0, 0))
    def _compute_distance(image, ctf, angle, centroid):
        diff_image = image - mask_op(ctf * _compute_mv(angle, centroid, frequency_grid))
        return jnp.sum((diff_image * jnp.conj(diff_image)).real)

    distances = _compute_distance(images, ctfs, angles, centroids)
    return jnp.argmin(distances, axis=1)


############# General Utilities ##########################


@eqx.filter_vmap(in_axes=(eqx.if_array(0)))
def _compute_ctf(relion_parameters):
    frequency_grid = relion_parameters["image_config"].get_frequency_grid(
        physical=True, full=True
    )
    return relion_parameters["transfer_theory"].ctf(
        frequency_grid,
        wavelength_in_angstroms=relion_parameters[
            "image_config"
        ].wavelength_in_angstroms,
        phase_shift=relion_parameters["transfer_theory"].phase_shift,
        amplitude_contrast_ratio=relion_parameters[
            "transfer_theory"
        ].amplitude_contrast_ratio,
        outputs_exp=False,
    )


def _compute_mv(angle, vector, frequency_grid):
    rotation_op = RotateFFT(angle, frequency_grid, dtype=vector.dtype)
    return rotation_op.mv(vector)


def _compute_adj_mv(angle, vector, frequency_grid):
    rotation_op = RotateFFT(angle, frequency_grid, dtype=vector.dtype)
    return rotation_op.adj_mv(vector)


def _compute_adj_mv_batch(angles, vectors, frequency_grid, batch_size=250):
    @eqx.filter_vmap(in_axes=0)
    def body_fn(x):
        return _compute_adj_mv(x[0], x[1], frequency_grid)

    return filter_bmap(
        lambda x: body_fn(x),
        (angles, vectors),
        batch_size=batch_size,
    )


def _compute_mv_batch(angles, vectors, frequency_grid, batch_size=250):
    @eqx.filter_vmap(in_axes=0)
    def body_fn(x):
        return _compute_mv(x[0], x[1], frequency_grid)

    return filter_bmap(
        lambda x: body_fn(x),
        (angles, vectors),
        batch_size=batch_size,
    )
