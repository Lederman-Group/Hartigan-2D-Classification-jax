# from typing import Literal

# import equinox as eqx
# import jax
# import jax.numpy as jnp
# import jax.random as jr
# from cryojax.coordinates import make_coordinate_grid
# from cryojax.jax_util import filter_bmap
# from jaxtyping import Array, Float, Int, PRNGKeyArray
# from tqdm import tqdm

# from ._base_classes import AbstractMRA
# from ._grid_search import AngleGridSearch, search_for_best_angle
# from ._init_strategies import kmeans_plusplus_init
# from ._jax_util import (
#     _compute_adj_mv_batch,
# )
# from ._mask import MaskOperator
# from ._mra_lloyd import LloydClusterAssigner
# from ._rotation_op import Rotate


# class _OnlineHartiganCarry(eqx.Module):
#     lhs_centroids: Float[Array, "n_centroids y_dim x_dim"]
#     rhs_centroids: Float[Array, "n_centroids y_dim x_dim"]
#     angles: Float[Array, "n_images n_centroids"]
#     assignments: Int[Array, " n_images"]
#     old_assignments: Int[Array, " n_images"]
#     class_sizes: Int[Array, " n_centroids"]


# class OnlineHartiganAveraging(eqx.Module):
#     """Class for computing the centroids of clusters in K-means clustering."""

#     n_clusters: int
#     coordinate_grid: Float[Array, "y_dim x_dim 2"]

#     def __init__(self, n_clusters: int, coordinate_grid):
#         self.n_clusters = n_clusters
#         self.coordinate_grid = coordinate_grid

#     def __call__(self, images, angles, assignments, *, n_images_in_parallel=1):
#         assigned_angles = angles[jnp.arange(images.shape[0]), assignments]

#         # print("Adjoint images")
#         adj_images = _compute_adj_mv_batch(
#             assigned_angles,
#             images,
#             self.coordinate_grid,
#             batch_size=n_images_in_parallel,
#         )

#         # print("Adjoint ctfs^2")
#         denom_weights = _compute_adj_mv_batch(
#             assigned_angles,
#             jnp.ones(images.shape),
#             self.coordinate_grid,
#             batch_size=n_images_in_parallel,
#         )

#         # print("averaging")
#         lhs_centroids, rhs_centroids = filter_bmap(
#             lambda x: _compute_averaging_num_and_den(
#                 adj_images, assignments, denom_weights, x
#             ),
#             xs=jnp.arange(self.n_clusters),
#             batch_size=1,
#         )

#         return lhs_centroids, rhs_centroids


# class OnlineHartiganMRA(AbstractMRA):
#     max_iters: int
#     batch_size_per_class: int
#     n_clusters: int
#     angle_grid_search: AngleGridSearch

#     def __init__(
#         self,
#         max_iters: int,
#         batch_size_per_class: int,
#         n_clusters: int,
#         angle_grid_search: AngleGridSearch,
#     ):
#         self.max_iters = max_iters
#         self.batch_size_per_class = batch_size_per_class
#         self.n_clusters = n_clusters
#         self.angle_grid_search = angle_grid_search

#     def fit(
#         self,
#         key: PRNGKeyArray,
#         images: Float[Array, "n_images y_dim x_dim"],
#         mask_operator: MaskOperator,
#         init_method: Literal["kmeans++", "random", "random partition"],
#         *,
#         n_images_in_parallel: int = 1,
#     ):
#         # Load
#         key_data, key_init = jr.split(key)
#         coordinate_grid = make_coordinate_grid(images.shape[-2:], grid_spacing=1.0)

#         subset_size = self.n_clusters * self.batch_size_per_class
#         if subset_size < images.shape[0]:
#             images_subset = jr.choice(
#                 key_data,
#                 images,
#                 (subset_size,),
#                 replace=False,
#             )
#         else:
#             images_subset = images

#         lloyd_assigner = LloydClusterAssigner(
#             coordinate_grid=coordinate_grid,
#             mask_operator=mask_operator,
#         )
#         kmeans_averaging = OnlineHartiganAveraging(
#             n_clusters=self.n_clusters,
#             coordinate_grid=coordinate_grid,
#         )

#         if init_method == "kmeans++":
#             initial_centroids = kmeans_plusplus_init(
#                 images_subset,
#                 self.n_clusters,
#                 key_init,
#                 self.angle_grid_search,
#                 coordinate_grid=coordinate_grid,
#                 n_images_in_parallel=n_images_in_parallel,
#             )
#         elif init_method == "random":
#             initial_centroids = jr.choice(
#                 key_init, images_subset, (self.n_clusters,), replace=False
#             )
#         elif init_method == "random partition":
#             random_assignments = jr.randint(
#                 key_init, (images_subset.shape[0],), 0, self.n_clusters
#             )
#             lhs, rhs = kmeans_averaging(
#                 images_subset,
#                 jnp.zeros((images_subset.shape[0], self.n_clusters)),
#                 random_assignments,
#                 n_images_in_parallel=n_images_in_parallel,
#             )
#             initial_centroids = mask_operator(_safe_divide(rhs, lhs))
#         else:
#             raise ValueError(f"Invalid init_method: {init_method}")

#         # dummy angles for first iteration
#         # angles = jnp.zeros((images_subset.shape[0], initial_centroids.shape[0]))

#         centers, assignments, n_iters = run_mra_hartigan_kmeans(
#             images_subset,
#             initial_centroids,
#             lloyd_assigner,
#             kmeans_averaging,
#             self.angle_grid_search,
#             mask_operator,
#             max_iters=self.max_iters,
#             n_images_in_parallel=n_images_in_parallel,
#         )

#         centers, assignments = _compute_final_classes(
#             images,
#             centers,
#             lloyd_assigner,
#             kmeans_averaging,
#             angle_grid_search=self.angle_grid_search,
#             mask_operator=mask_operator,
#             n_images_in_parallel=n_images_in_parallel,
#         )

#         return centers, assignments, n_iters


# ### Averaging utils ###


# @eqx.filter_vmap(in_axes=(None, None, None, 0))
# def _compute_averaging_num_and_den(adj_images, assignments, denom_weights, cluster_idx):
#     def _compute_num_and_den():
#         where_cluster = jnp.where(cluster_mask, True, False)[:, None, None]
#         rhs_centroids = jnp.sum(
#             adj_images,
#             axis=0,
#             where=where_cluster,
#         )
#         lhs_centroid = jnp.sum(
#             denom_weights,
#             axis=0,
#             where=where_cluster,
#         )
#         return lhs_centroid, rhs_centroids

#     def _dummy_compute_num_and_den():
#         return jnp.zeros_like(denom_weights[0]), jnp.zeros_like(adj_images[0])

#     cluster_mask = assignments == cluster_idx
#     return jax.lax.cond(
#         jnp.isclose(jnp.sum(cluster_mask), 0.0),
#         _dummy_compute_num_and_den,
#         _compute_num_and_den,
#     )


# def _safe_divide(num, den):
#     return jax.lax.cond(
#         jnp.isclose(den, 0.0).all(),
#         lambda: jnp.zeros_like(num),
#         lambda: num / (den + 1e-6),
#     )


# #### Assignment utils ####
# def _compute_hartigan_score_single(
#     image,
#     angle,
#     lhs_centroid,
#     rhs_centroid,
#     centroid_idx,
#     assignment,
#     coordinate_grid,
#     mask_operator,
# ):
#     sign = jax.lax.cond(
#         centroid_idx != assignment,
#         lambda _: 1.0,
#         lambda _: -1.0,
#         operand=None,
#     )
#     rotation_op = Rotate(angle, coordinate_grid, dtype=image.dtype)
#     adj_op_eval = rotation_op.adj_mv(jnp.ones_like(image))

#     centroid = mask_operator(_safe_divide(rhs_centroid, lhs_centroid))

#     lhs_pert_centroid = lhs_centroid + sign * adj_op_eval
#     rhs_pert_centroid = rhs_centroid + sign * rotation_op.adj_mv(image)

#     pert_centroid = mask_operator(
#         _safe_divide(
#             rhs_pert_centroid,
#             lhs_pert_centroid,
#         )
#     )

#     perturbation_norm = jnp.sum(
#         jnp.abs(jnp.sqrt(lhs_centroid) * (centroid - pert_centroid)) ** 2,
#         axis=(-2, -1),
#     )

#     # jax.debug.print(
#     #     "lhs is nan: {lhs_nan}, diff is nan: {diff_nan}",
#     #     lhs_nan=jnp.isnan(jnp.sqrt(lhs_centroid)).any(),
#     #     diff_nan=jnp.isnan(centroid - pert_centroid).any(),
#     # )

#     distance_to_perturbed = jnp.sum(
#         jnp.abs(image - mask_operator(rotation_op.mv(pert_centroid))) ** 2,
#         axis=(-2, -1),
#     )

#     # jax.debug.print(
#     #     "pert. norm = {pert_norm}, dist to pert. = {dist_to_pert}",
#     #     pert_norm=perturbation_norm,
#     #     dist_to_pert=distance_to_perturbed,
#     # )

#     hartigan_score = distance_to_perturbed + sign * perturbation_norm

#     return hartigan_score, lhs_pert_centroid, rhs_pert_centroid


# @eqx.filter_vmap(in_axes=(None, 0, 0, 0, 0, 0, None, None, None))
# def _compute_online_hartigan_score(
#     image,
#     angle,
#     lhs_centroid,
#     rhs_centroid,
#     centroid_idx,
#     cluster_population,
#     assignment,
#     coordinate_grid,
#     mask_operator,
# ):
#     cond1 = centroid_idx == assignment
#     cond2 = cluster_population <= 1

#     # jax.debug.print(
#     #     "Computing Hartigan score for centroid "
#     #     "{centroid_idx} with population {population}. "
#     #     "Assignment: {assignment}, cond1: {cond1}, cond2: {cond2}",
#     #     centroid_idx=centroid_idx,
#     #     population=cluster_population,
#     #     assignment=assignment,
#     #     cond1=cond1,
#     #     cond2=cond2,
#     # )
#     return jax.lax.cond(
#         jnp.logical_and(cond1, cond2),
#         lambda _: (-jnp.inf, lhs_centroid, rhs_centroid),
#         lambda _: _compute_hartigan_score_single(
#             image=image,
#             angle=angle,
#             lhs_centroid=lhs_centroid,
#             rhs_centroid=rhs_centroid,
#             centroid_idx=centroid_idx,
#             assignment=assignment,
#             coordinate_grid=coordinate_grid,
#             mask_operator=mask_operator,
#         ),
#         operand=None,
#     )


# # ################# Clustering Algorithms ########################
# def _locally_update_carry(
#     i,
#     carry: _OnlineHartiganCarry,
#     old_assignment,
#     new_assignment,
#     pert_centroids_lhs,
#     pert_centroids_rhs,
#     images,
#     angle_grid_search,
#     mask_operator,
#     kmeans_averaging,
#     n_images_in_parallel,
# ):
#     # idx_to_update = jnp.array([old_assignment, new_assignment])
#     assignments = carry["assignments"].at[i].set(new_assignment)

#     # lhs_centroids = carry.lhs_centroids.at[idx_to_update].set(
#     #     pert_centroids_lhs[idx_to_update]
#     # )
#     # rhs_centroids = carry.rhs_centroids.at[idx_to_update].set(
#     #     pert_centroids_rhs[idx_to_update]
#     # )

#     # upd_centroids = mask_operator(
#     #     _safe_divide(rhs_centroids[idx_to_update], lhs_centroids[idx_to_update])
#     # )

#     # upd_angles = filter_bmap(
#     #     lambda x: search_for_best_angle(x, upd_centroids, angle_grid_search),
#     #     xs=images,
#     #     batch_size=n_images_in_parallel,
#     # )

#     # angles = carry["angles"].at[:, idx_to_update].set(upd_angles)

#     lhs_centroids, rhs_centroids = kmeans_averaging(
#         images,
#         carry["angles"],
#         assignments,
#         n_images_in_parallel=n_images_in_parallel,
#     )

#     angles = filter_bmap(
#         lambda x: search_for_best_angle(
#             x,
#             mask_operator(_safe_divide(rhs_centroids, lhs_centroids)),
#             angle_grid_search,
#         ),
#         xs=images,
#         batch_size=n_images_in_parallel,
#     )

#     # angles = carry["angles"]

#     class_sizes = carry.class_sizes.at[old_assignment].add(-1)
#     class_sizes = class_sizes.at[new_assignment].add(1)

#     return _OnlineHartiganCarry(
#         lhs_centroids=lhs_centroids,
#         rhs_centroids=rhs_centroids,
#         angles=angles,
#         assignments=assignments,
#         old_assignments=carry.old_assignments,
#         class_sizes=class_sizes,
#     )


# @eqx.filter_jit
# def online_hartigan_step(
#     carry: _OnlineHartiganCarry,
#     images,
#     coordinate_grid,
#     mask_operator,
#     kmeans_averaging,
#     angle_grid_search,
#     n_images_in_parallel,
# ):
#     def body_fun(i, carry):
#         hartigan_scores, pert_centroids_lhs, pert_centroids_rhs = (
#             _compute_online_hartigan_score(
#                 images[i],
#                 carry["angles"][i],
#                 carry.lhs_centroids,
#                 carry.rhs_centroids,
#                 jnp.arange(carry.lhs_centroids.shape[0]),
#                 carry.class_sizes,
#                 carry["assignments"][i],
#                 coordinate_grid,
#                 mask_operator,
#             )
#         )

#         # jax.debug.print(
#         #     "Hartigan scores for image {i}: {scores}", i=i, scores=hartigan_scores
#         # )

#         # jax.debug.print("Cluster sizes: {sizes}", sizes=carry.class_sizes)
#         new_assignment = jnp.nanargmin(hartigan_scores)
#         old_assignment = carry["assignments"][i]

#         # assignments = carry["assignments"].at[i].set(new_assignment)

#         # class_sizes = carry.class_sizes.at[old_assignment].add(-1)
#         # class_sizes = class_sizes.at[new_assignment].add(1)

#         # lhs_centroids = carry.lhs_centroids.copy()

#         # lhs_centroids = lhs_centroids.at[old_assignment].set(
#         #     _remove_point_from_lhs_center(
#         #         lhs_centroids[old_assignment],
#         #         images[i],
#         #         carry["angles"][i, old_assignment],
#         #         coordinate_grid,
#         #     )
#         # )
#         # lhs_centroids = lhs_centroids.at[new_assignment].set(
#         #     _add_point_to_lhs_center(
#         #         lhs_centroids[new_assignment],
#         #         images[i],
#         #         carry["angles"][i, new_assignment],
#         #         coordinate_grid,
#         #     )
#         # )

#         # rhs_centroids = carry.rhs_centroids.copy()

#         # rhs_centroids = rhs_centroids.at[old_assignment].set(
#         #     _remove_point_from_rhs_center(
#         #         rhs_centroids[old_assignment],
#         #         images[i],
#         #         carry["angles"][i, old_assignment],
#         #         coordinate_grid,
#         #     )
#         # )
#         # rhs_centroids = rhs_centroids.at[new_assignment].set(
#         #     _add_point_to_rhs_center(
#         #         rhs_centroids[new_assignment],
#         #         images[i],
#         #         carry["angles"][i, new_assignment],
#         #         coordinate_grid,
#         #     )
#         # )

#         # carry = _OnlineHartiganCarry(
#         #     lhs_centroids=lhs_centroids,
#         #     rhs_centroids=rhs_centroids,
#         #     angles=carry["angles"],
#         #     assignments=assignments,
#         #     old_assignments=carry.old_assignments,
#         #     class_sizes=class_sizes,
#         # )

#         pred = jnp.not_equal(old_assignment, new_assignment)

#         carry = jax.lax.cond(
#             pred,
#             lambda x: _locally_update_carry(
#                 i,
#                 x,
#                 old_assignment,
#                 new_assignment,
#                 pert_centroids_lhs,
#                 pert_centroids_rhs,
#                 images,
#                 angle_grid_search,
#                 mask_operator,
#                 kmeans_averaging,
#                 n_images_in_parallel,
#             ),
#             lambda x: x,
#             operand=carry,
#         )

#         # lhs_centroids_alt, rhs_centroids_alt = kmeans_averaging(
#         #     images,
#         #     carry["angles"],
#         #     carry["assignments"],
#         #     n_images_in_parallel=n_images_in_parallel,
#         # )

#         # jax.debug.print(
#         #     "Diff in lhs centroids for image {i}: {diff}",
#         #     i=i,
#         #     diff=jnp.linalg.norm(carry.lhs_centroids - lhs_centroids_alt),
#         # )
#         # jax.debug.print(
#         #     "Diff in rhs centroids for image {i}: {diff}",
#         #     i=i,
#         #     diff=jnp.linalg.norm(carry.rhs_centroids - rhs_centroids_alt),
#         # )
#         return carry

#     old_assignments = carry["assignments"].copy()
#     carry = jax.lax.fori_loop(
#         0,
#         images.shape[0],
#         body_fun,
#         carry,
#     )
#     return eqx.tree_at(lambda x: x.old_assignments, carry, old_assignments)


# def run_mra_hartigan_kmeans(
#     images: Float[Array, "n_images y_dim x_dim"],
#     initial_centroids: Float[Array, "n_centroids y_dim x_dim"],
#     lloyd_assigner: LloydClusterAssigner,
#     kmeans_averaging: OnlineHartiganAveraging,
#     angle_grid_search: AngleGridSearch,
#     mask_operator: MaskOperator,
#     max_iters=100,
#     *,
#     n_images_in_parallel=1,
# ) -> tuple[Float[Array, "n_centroids y_dim x_dim"], Int[Array, " n_images"], int]:
#     centroids = initial_centroids.copy()
#     # centroids = kmeans_averaging.mask_operator(centroids)

#     angles = filter_bmap(
#         lambda x: search_for_best_angle(x, initial_centroids, angle_grid_search),
#         xs=images,
#         batch_size=n_images_in_parallel,
#     )

#     assignments = lloyd_assigner(
#         images,
#         angles,
#         centroids,
#         n_images_in_parallel=n_images_in_parallel,
#     )
#     lhs_centroids, rhs_centroids = kmeans_averaging(
#         images,
#         angles,
#         assignments,
#         n_images_in_parallel=n_images_in_parallel,
#     )
#     centroids = mask_operator(_safe_divide(rhs_centroids, lhs_centroids))
#     angles = filter_bmap(
#         lambda x: search_for_best_angle(x, centroids, angle_grid_search),
#         xs=images,
#         batch_size=n_images_in_parallel,
#     )

#     assignments = lloyd_assigner(
#         images,
#         angles,
#         centroids,
#         n_images_in_parallel=n_images_in_parallel,
#     )
#     lhs_centroids, rhs_centroids = kmeans_averaging(
#         images,
#         angles,
#         assignments,
#         n_images_in_parallel=n_images_in_parallel,
#     )
#     centroids = mask_operator(_safe_divide(rhs_centroids, lhs_centroids))
#     angles = filter_bmap(
#         lambda x: search_for_best_angle(x, centroids, angle_grid_search),
#         xs=images,
#         batch_size=n_images_in_parallel,
#     )

#     # dummy angles for first iteration
#     # angles = jnp.zeros((images.shape[0], centroids.shape[0]))
#     old_assignments = assignments.copy() - 1

#     carry = _OnlineHartiganCarry(
#         lhs_centroids=lhs_centroids,
#         rhs_centroids=rhs_centroids,
#         angles=angles,
#         assignments=assignments,
#         old_assignments=old_assignments,
#         class_sizes=jnp.bincount(assignments, length=centroids.shape[0]),
#     )

#     n_iters = 0

#     for i in tqdm(range(max_iters)):
#         n_iters += 1
#         carry = online_hartigan_step(
#             carry,
#             images,
#             kmeans_averaging.coordinate_grid,
#             mask_operator,
#             kmeans_averaging,
#             angle_grid_search,
#             n_images_in_parallel,
#         )
#         print(carry.class_sizes)

#         if jnp.all(carry["assignments"] == carry.old_assignments):
#             break

#     centroids = mask_operator(_safe_divide(carry.rhs_centroids, carry.lhs_centroids))
#     return centroids, carry["assignments"], n_iters


# ### Probably move to another module
# def _compute_final_classes(
#     images,
#     centers,
#     loyd_assigner: LloydClusterAssigner,
#     kmeans_averaging: OnlineHartiganAveraging,
#     angle_grid_search: AngleGridSearch,
#     mask_operator: MaskOperator,
#     *,
#     n_images_in_parallel=1,
# ):
#     angles = filter_bmap(
#         lambda x: search_for_best_angle(x, centers, angle_grid_search),
#         xs=images,
#         batch_size=n_images_in_parallel,
#     )

#     # angles = jnp.zeros((images.shape[0], centers.shape[0]))

#     assignments = loyd_assigner(
#         images,
#         angles,
#         centers,
#         n_images_in_parallel=n_images_in_parallel,
#     )

#     lhs_centroids, rhs_centroids = kmeans_averaging(
#         images,
#         angles,
#         assignments,
#         n_images_in_parallel=n_images_in_parallel,
#     )
#     centroids = mask_operator(_safe_divide(rhs_centroids, lhs_centroids))

#     return centroids, assignments
