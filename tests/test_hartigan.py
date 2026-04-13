# import jax


# jax.config.update("jax_enable_x64", True)
# import jax.numpy as jnp
# import numpy as np
# import pytest

# from hartigan_2dclass.kmeans import kmeans_random_init, run_hartigan_kmeans


# def run_hartigan_kmeans_numpy(data, init_centers, max_iters=1000):
#     def _compute_labels_lloyd(centers, data):
#         distances = np.sum((data[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
#         return np.argmin(distances, axis=1)

#     def _compute_centers(data, labels, centers):
#         for i in range(centers.shape[0]):
#             centers[i] = np.sum(data[labels == i], axis=0) / np.sum(labels == i)
#         return centers

#     def _compute_label_hartigan(centers, cluster_sizes, data_point, label_point):
#         distances = np.sum((data_point[None, ...] - centers) ** 2, axis=-1)

#         for i in range(centers.shape[0]):
#             if label_point == i:
#                 if cluster_sizes[i] <= 1:
#                     distances[i] = 0.0
#                 else:
#                     scale_factor = cluster_sizes[i] / (cluster_sizes[i] - 1)
#                     distances[i] *= scale_factor

#             else:
#                 scale_factor = cluster_sizes[i] / (cluster_sizes[i] + 1)
#                 distances[i] *= scale_factor
#         return np.argmin(distances)

#     max_iters = 100

#     # Initial quantities
#     labels = _compute_labels_lloyd(init_centers, data)
#     centers = _compute_centers(data, labels, init_centers.copy())
#     cluster_sizes = np.bincount(labels, minlength=init_centers.shape[0])

#     # Variables to update
#     old_labels = labels.copy()
#     counter = 0
#     for _ in range(max_iters):
#         for j in range(data.shape[0]):
#             new_label = _compute_label_hartigan(
#                 centers, cluster_sizes, data[j], labels[j]
#             )
#             if new_label != labels[j]:
#                 # centers = _compute_centers(data, labels, centers)
#                 n_clust = cluster_sizes[labels[j]]
#                 centers[labels[j]] = (centers[labels[j]] * n_clust - data[j]) / (
#                     n_clust - 1.0
#                 )

#                 n_clust = cluster_sizes[new_label]
#                 centers[new_label] = (centers[new_label] * n_clust + data[j]) / (
#                     n_clust + 1.0
#                 )

#                 cluster_sizes[labels[j]] -= 1
#                 cluster_sizes[new_label] += 1
#                 labels[j] = new_label
#         counter += 1
#         if np.array_equal(labels, old_labels):
#             break
#         else:
#             old_labels = labels.copy()

#     return centers, labels, counter


# def generate_data(key, n_clusters, dimension, cluster_sizes, noise_variance):
#     var_prior = 1.0
#     key_centers, key_noise = jax.random.split(key, 2)

#     # Generate data
#     true_centers = jax.random.normal(
#         key_centers, shape=(n_clusters, dimension)
#     ) * jnp.sqrt(var_prior)
#     true_labels = jnp.arange(n_clusters).repeat(cluster_sizes)

#     data = true_centers[true_labels] + jax.random.normal(
#         key_noise, shape=(true_labels.shape[0], dimension)
#     ) * jnp.sqrt(noise_variance)

#     return data, true_centers, true_labels


# @pytest.mark.parametrize("dimension", [10, 50, 100])
# @pytest.mark.parametrize("noise_variance", [1.0, 4.0, 9.0])
# def test_hartigan_kmeans(dimension, noise_variance):
#     # dimension = 100
#     # noise_variance = 4.0
#     key = jax.random.key(0)

#     key_data, key_init = jax.random.split(key, 2)

#     n_clusters = 5
#     size_per_cluster = 100
#     size_clusters = jnp.ones(n_clusters, dtype=jnp.int32) * size_per_cluster

#     data, _, _ = generate_data(
#         key_data, n_clusters, dimension, size_clusters, noise_variance
#     )

#     init_centers, _ = kmeans_random_init(data, n_clusters, key=key_init)

#     centers_np, labels_np, counter_np = run_hartigan_kmeans_numpy(
#         np.asanyarray(data), np.asanyarray(init_centers), max_iters=1000
#     )

#     hartigan_results = run_hartigan_kmeans(data, init_centers, max_iters=1000)

#     assert jnp.allclose(
#         centers_np, hartigan_results.centers, atol=1e-5
#     ), "centers do not match"
#     assert (labels_np == hartigan_results.labels).all(), "labels do not match"
#     assert counter_np == hartigan_results.n_iterations, "Counter does not match"
