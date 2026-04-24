# from typing import Literal

# import cryojax.ndimage as cxim
# import equinox as eqx
# import jax
# import jax.numpy as jnp
# import jax.random as jr
# from cryojax.jax_util import filter_bmap
# from cryojax.simulator import BasicImageConfig
# from jaxtyping import Array, Float, Int, PRNGKeyArray
# from tqdm import tqdm

# from hartigan_2dclass.grid_search import (
#     RealSpaceHierarchicalAngleSearch,
#     vmaped_angle_search,
# )
# from hartigan_2dclass.operators import LowpassFilter, RealMask, Rotate

# from ._averaging import MRAAveraging, MRAClassAverage
# from ._base_classes import AbstractMRA, BaseClusterAssigner
# from ._init_strategies import kmeans_plusplus_init, random_partition_init
# from ._mra_lloyd import LloydClusterAssigner


# class HartiganClusterAssigner(BaseClusterAssigner):
#     """Class for assigning clusters in K-means clustering using Hartigan's algorithm."""

#     coordinate_grid: Float[Array, "y_dim x_dim 2"]
#     mask_operator: RealMask

#     def __call__(
#         self,
#         images: Float[Array, "n_images y_dim x_dim"],
#         angles: Float[Array, "n_images n_classes"],
#         mra_class_avgs: MRAClassAverage,
#         curr_assignments: Int[Array, " n_images"],
#         n_classes: int,
#         *,
#         n_images_in_parallel: int = 1,
#     ) -> Int[Array, " n_images"]:
#         return _compute_assignments_bhartigan(
#             images,
#             angles,
#             mra_class_avgs,
#             curr_assignments,
#             n_classes,
#             self.coordinate_grid,
#             self.mask_operator,
#             n_images_in_parallel=n_images_in_parallel,
#         )


# class HartiganMRA(AbstractMRA):
#     max_iters: int
#     batch_size_per_class: int
#     n_clusters: int
#     angle_grid_search: RealSpaceHierarchicalAngleSearch

#     def __init__(
#         self,
#         max_iters: int,
#         batch_size_per_class: int,
#         n_clusters: int,
#         angle_grid_search: RealSpaceHierarchicalAngleSearch,
#     ):
#         self.max_iters = max_iters
#         self.batch_size_per_class = batch_size_per_class
#         self.n_clusters = n_clusters
#         self.angle_grid_search = angle_grid_search

#     def fit(
#         self,
#         key: PRNGKeyArray,
#         images: Float[Array, "n_images y_dim x_dim"],
#         mask_operator: RealMask,
#         image_config: BasicImageConfig,
#         init_method: Literal["kmeans++", "random", "random partition"],
#         *,
#         n_images_in_parallel: int = 1,
#     ):
#         # Load
#         key_data, key_init = jr.split(key)
#         coordinate_grid = image_config.get_coordinate_grid(physical=False)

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
#         hart_assigner = HartiganClusterAssigner(
#             coordinate_grid=coordinate_grid,
#             mask_operator=mask_operator,
#         )
#         kmeans_averaging = MRAAveraging(
#             n_clusters=self.n_clusters,
#             coordinate_grid=coordinate_grid,
#         )

#         if init_method == "kmeans++":
#             initial_class_avgs = kmeans_plusplus_init(
#                 images_subset,
#                 self.n_clusters,
#                 key_init,
#                 self.angle_grid_search,
#                 coordinate_grid=coordinate_grid,
#                 n_images_in_parallel=n_images_in_parallel,
#             )
#         elif init_method == "random":
#             initial_class_avgs = jr.choice(
#                 key_init, images_subset, (self.n_clusters,), replace=False
#             )
#         elif init_method == "random partition":
#             initial_class_avgs = random_partition_init(
#                 key_init,
#                 images_subset,
#                 self.n_clusters,
#                 kmeans_averaging=kmeans_averaging,
#                 n_images_in_parallel=n_images_in_parallel,
#             ).get(mask_operator)
#             lp_filter = LowpassFilter(
#                 image_config.get_frequency_grid(physical=True),
#                 frequency_cutoff=1 / 60,  # 60A resolution cutoff
#                 grid_spacing=image_config.pixel_size,
#             )
#             filter_fn = eqx.filter_vmap(
#                 lambda x: cxim.irfftn(lp_filter(cxim.rfftn(x))), in_axes=0
#             )
#             initial_class_avgs = filter_fn(initial_class_avgs)

#         else:
#             raise ValueError(f"Invalid init_method: {init_method}")

#         angles = filter_bmap(
#            lambda x: vmaped_angle_search(x, initial_class_avgs, self.angle_grid_search),
#             xs=images_subset,
#             batch_size=n_images_in_parallel,
#         )
#         # angles = jnp.zeros((images.shape[0], self.n_clusters))

#         centers, _, n_iters = run_mra_hartigan_kmeans(
#             images_subset,
#             angles,
#             initial_class_avgs,
#             lloyd_assigner,
#             hart_assigner,
#             kmeans_averaging,
#             mask_operator=mask_operator,
#             angle_grid_search=self.angle_grid_search,
#             max_iters=self.max_iters,
#             n_images_in_parallel=n_images_in_parallel,
#         )

#         centers, assignments = _compute_final_classes(
#             images,
#             centers,
#             lloyd_assigner,
#             kmeans_averaging,
#             angle_grid_search=self.angle_grid_search,
#             n_images_in_parallel=n_images_in_parallel,
#         )

#         return centers, assignments, n_iters


# #### Assignment utils ####
# def _compute_hartigan_score_single(
#     image: Float[Array, "y_dim x_dim"],
#     angle: Float[Array, ""],
#     mra_class_avg: MRAClassAverage,
#     centroid_idx: Int[Array, ""],
#     assignment: Int[Array, ""],
#     coordinate_grid: Float[Array, "y_dim x_dim 2"],
#     mask_operator: RealMask,
# ):
#     sign = jax.lax.cond(
#         centroid_idx != assignment,
#         lambda _: 1.0,
#         lambda _: -1.0,
#         operand=None,
#     )
#     rotation_op = Rotate(angle, coordinate_grid, dtype=image.dtype)
#     adj_op_eval = rotation_op.adj_mv(jnp.ones_like(image))

#     class_avg = mra_class_avg.get(mask_operator)

#     pert_class_avg = MRAClassAverage(
#         lhs=mra_class_avg.lhs + sign * adj_op_eval,
#         rhs=mra_class_avg.rhs + sign * rotation_op.adj_mv(image),
#     ).get(mask_operator)

#     perturbation_norm = jnp.sum(
#         jnp.abs(jnp.sqrt(mra_class_avg.lhs) * (class_avg - pert_class_avg)) ** 2,
#         axis=(-2, -1),
#     )

#     distance_to_perturbed = jnp.sum(
#         jnp.abs(image - mask_operator(rotation_op.mv(pert_class_avg))) ** 2,
#         axis=(-2, -1),
#     )

#     hartigan_score = distance_to_perturbed + sign * perturbation_norm

#     return hartigan_score


# @eqx.filter_vmap(in_axes=(0, 0, None, None, None, 0, None, None))
# @eqx.filter_vmap(in_axes=(None, 0, 0, 0, 0, None, None, None))
# def _compute_hartigan_score(
#     image: Float[Array, "y_dim x_dim"],
#     angle: Float[Array, ""],
#     mra_class_avg: MRAClassAverage,
#     centroid_idx: Int[Array, ""],
#     cluster_population: Int[Array, ""],
#     assignment: Int[Array, ""],
#     coordinate_grid: Float[Array, "y_dim x_dim 2"],
#     mask_operator: RealMask,
# ):
#     return jax.lax.cond(
#         jnp.logical_and(centroid_idx == assignment, cluster_population <= 1),
#         lambda _: -jnp.inf,
#         lambda _: _compute_hartigan_score_single(
#             image,
#             angle,
#             mra_class_avg,
#             centroid_idx,
#             assignment,
#             coordinate_grid,
#             mask_operator,
#         ),
#         operand=None,
#     )


# @eqx.filter_jit
# def _compute_assignments_bhartigan(
#     images: Float[Array, "n_images y_dim x_dim"],
#     angles: Float[Array, "n_images n_classes"],
#     mra_class_avgs: MRAClassAverage,
#     assignments: Int[Array, " n_images"],
#     n_clusters: int,
#     coordinate_grid: Float[Array, "y_dim x_dim 2"],
#     mask_operator: RealMask,
#     n_images_in_parallel: int,
# ):
#     cluster_population = jnp.bincount(assignments, length=n_clusters)
#     scores = filter_bmap(
#         lambda x: _compute_hartigan_score(
#             x[0],
#             x[1],
#             mra_class_avgs,
#             jnp.arange(n_clusters),
#             cluster_population,
#             x[2],
#             coordinate_grid,
#             mask_operator,
#         ),
#         xs=(images, angles, assignments),
#         batch_size=n_images_in_parallel,
#     )
#     return jnp.argmin(scores, axis=1)


# # ################# Clustering Algorithms ########################


# def run_mra_hartigan_kmeans(
#     images: Float[Array, "n_images y_dim x_dim"],
#     angles: Float[Array, "n_images n_classes"],
#     initial_class_avgs: Float[Array, "n_classes y_dim x_dim"],
#     lloyd_assigner: LloydClusterAssigner,
#     hart_assigner: HartiganClusterAssigner,
#     kmeans_averaging: MRAAveraging,
#     mask_operator: RealMask,
#     angle_grid_search: RealSpaceHierarchicalAngleSearch,
#     max_iters=100,
#     *,
#     n_images_in_parallel=1,
# ) -> tuple[Float[Array, "n_classes y_dim x_dim"], Int[Array, " n_images"], int]:
#     n_classes = initial_class_avgs.shape[0]
#     # centroids = kmeans_averaging.mask_operator(centroids)

#     # preliminary Lloyd run
#     assignments = lloyd_assigner(
#         images,
#         angles,
#         initial_class_avgs,
#         n_images_in_parallel=n_images_in_parallel,
#     )
#     # class_avgs = kmeans_averaging(
#     #     images,
#     #     angles,
#     #     assignments,
#     #     n_images_in_parallel=n_images_in_parallel,
#     # )
#     # angles = filter_bmap(
#     #     lambda x: vmaped_angle_search(
#     #         x, class_avgs.get(mask_operator), angle_grid_search
#     #     ),
#     #     xs=images,
#     #     batch_size=n_images_in_parallel,
#     # )
#     # assignments = lloyd_assigner(
#     #     images,
#     #     angles,
#     #     class_avgs.get(mask_operator),
#     #     n_images_in_parallel=n_images_in_parallel,
#     # )

#     old_assignments = assignments.copy()
#     old_old_assignments = assignments.copy()
#     n_iters = 0

#     for i in tqdm(range(max_iters)):
#         n_iters += 1
#         class_avgs = kmeans_averaging(
#             images,
#             angles,
#             assignments,
#             n_images_in_parallel=n_images_in_parallel,
#         )

#         angles = filter_bmap(
#             lambda x: vmaped_angle_search(
#                 x, class_avgs.get(mask_operator), angle_grid_search
#             ),
#             xs=images,
#             batch_size=n_images_in_parallel,
#         )

#         assignments = hart_assigner(
#             images=images,
#             angles=angles,
#             mra_class_avgs=class_avgs,
#             curr_assignments=assignments,
#             n_classes=n_classes,
#             n_images_in_parallel=n_images_in_parallel,
#         )

#         if jnp.all(assignments == old_assignments):
#             break
#         if i > 1 and jnp.all(assignments == old_old_assignments):
#             break
#         old_old_assignments = old_assignments.copy()
#         old_assignments = assignments.copy()
#     return class_avgs.get(mask_operator), assignments, n_iters


# ### Probably move to another module
# def _compute_final_classes(
#     images: Float[Array, "n_images y_dim x_dim"],
#     class_averages_as_array: Float[Array, "n_classes y_dim x_dim"],
#     lloyd_assigner: LloydClusterAssigner,
#     kmeans_averaging: MRAAveraging,
#     angle_grid_search: RealSpaceHierarchicalAngleSearch,
#     *,
#     n_images_in_parallel: int = 1,
# ):
#     # n_clusters = class_averages_as_array.shape[0]
#     # angles = jnp.zeros((images.shape[0], n_clusters))
#     angles = filter_bmap(
#         lambda x: vmaped_angle_search(x, class_averages_as_array, angle_grid_search),
#         xs=images,
#         batch_size=n_images_in_parallel,
#     )

#     assignments = lloyd_assigner(
#         images,
#         angles,
#         class_averages_as_array,
#         n_images_in_parallel=n_images_in_parallel,
#     )

#     class_averages = kmeans_averaging(
#         images,
#         angles,
#         assignments,
#         n_images_in_parallel=n_images_in_parallel,
#     ).get(lloyd_assigner.mask_operator)

#     return class_averages, assignments
