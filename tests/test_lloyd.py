# import jax


# jax.config.update("jax_enable_x64", True)
# import jax.numpy as jnp
# import numpy as np
# import pytest

# from hartigan_2dclass.kmeans import kmeans_random_init, run_lloyd_kmeans


def test_dummy():
    assert True


# def run_lloyd_kmeans_numpy(data, init_centers, max_iters=1000):
#     def _assign_labels(data, centers):
#         distances = jnp.linalg.norm(data[:, None] - centers[None, :], axis=-1)
#         return jnp.argmin(distances, axis=1)

#     def _compute_centers(data, labels, centers):
#         for i in range(centers.shape[0]):
#             centers[i] = jnp.mean(data[labels == i], axis=0)
#         return centers

#     data = np.asarray(data)
#     centers = np.asarray(init_centers).copy()
#     labels = _assign_labels(data, centers)

#     old_labels = labels - 1
#     counter = 0
#     for _ in range(max_iters):
#         centers = _compute_centers(data, labels, centers)
#         labels = _assign_labels(data, centers)
#         counter += 1
#         if jnp.all(labels == old_labels):
#             break
#         old_labels = labels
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
# def test_lloyd_kmeans(dimension, noise_variance):
#     key = jax.random.key(0)

#     key_data, key_init = jax.random.split(key, 2)

#     n_clusters = 5
#     size_per_cluster = 100
#     size_clusters = jnp.ones(n_clusters, dtype=jnp.int32) * size_per_cluster

#     data, _, _ = generate_data(
#         key_data, n_clusters, dimension, size_clusters, noise_variance
#     )

#     init_centers, _ = kmeans_random_init(data, n_clusters, key=key_init)

#     centers_np, labels_np, counter_np = run_lloyd_kmeans_numpy(
#         data, init_centers, max_iters=1000
#     )

#     lloyd_results = run_lloyd_kmeans(data, init_centers, max_iters=1000)

#     assert jnp.allclose(
#         centers_np, lloyd_results.centers, atol=1e-5
#     ), "centers do not match"
#     assert (labels_np == lloyd_results.labels).all(), "labels do not match"
#     assert counter_np == lloyd_results.n_iterations, "Counter does not match"
