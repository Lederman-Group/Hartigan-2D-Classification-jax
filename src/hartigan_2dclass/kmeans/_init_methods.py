from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray

from ._common_functions import compute_centers


@partial(jax.jit, static_argnums=(1,))
def kmeans_plusplus_init(
    data: Float[Array, "n d"], K: int, key: PRNGKeyArray
) -> Tuple[Float[Array, "K d"], Int[Array, " K"]]:
    """
    K-means++ initialization for k-means clustering.

    **Arguments:**
        data: The data to cluster, shape (n, d).
        K: The number of clusters.
        key: A JAX random key.
    **Returns:**
        centers: The initial centers, shape (K, d).
        indices: The indices of the data points used as initial centers, shape (K,).
    """
    key, subkey = jax.random.split(key)
    init_centers = jnp.zeros((K, data.shape[-1]), dtype=data.dtype)
    indices = jnp.zeros((K,), dtype=int)

    first_index = jax.random.choice(subkey, data.shape[0])
    indices = indices.at[0].set(first_index)
    init_centers = init_centers.at[0].set(data[indices[0]])

    def body_fun(i, val):
        centers, indices, key = val
        mask = jnp.arange(K) < i
        valid_centers = jnp.where(mask[:, None], centers, jnp.inf)

        distances = jnp.linalg.norm(data[:, None, :] - valid_centers, axis=-1)
        min_distances = jnp.min(distances, axis=1) ** 2

        key, subkey = jax.random.split(key)
        new_index = jax.random.choice(
            subkey, data.shape[0], p=min_distances / jnp.sum(min_distances)
        )
        indices = indices.at[i].set(new_index)
        centers = centers.at[i].set(data[new_index])
        return (centers, indices, key)

    centers, indices, _ = jax.lax.fori_loop(1, K, body_fun, (init_centers, indices, key))
    return centers, indices


def kmeans_random_init(
    data: Float[Array, "n d"], K: int, key: PRNGKeyArray
) -> Tuple[Float[Array, "K d"], Int[Array, " K"]]:
    """
    Random initialization for k-means clustering.

    **Arguments:**
        data: The data to cluster, shape (n, d).
        K: The number of clusters.
        key: A JAX random key.
    **Returns:**
        centers: The initial centers, shape (K, d).
        indices: The indices of the data points used as initial centers, shape (K,).
    """
    indices = jax.random.choice(key, data.shape[0], (K,), replace=False)
    return data[indices], indices


def kmeans_init_from_random_partition(
    data: Float[Array, "n d"],
    K: int,
    key: PRNGKeyArray,
    *,
    labels: Int[Array, " n"] | None = None,
) -> Tuple[Float[Array, "K d"], Int[Array, " n"]]:
    """
    Random partition initialization for k-means clustering.

    **Arguments:**
        data: The data to cluster, shape (n, d).
        K: The number of clusters.
        key: A JAX random key.
        labels: Optional true labels for the data points, shape (n,). If provided,
                the initial partition will be based on these labels.
    **Returns:**
        partition: The initial partition of the data points into clusters, shape (n,).
        centers: The initial centers, shape (K, d).
    """
    if labels is not None:
        partition = jax.random.choice(key, labels, shape=(data.shape[0],), replace=False)
    else:
        partition = jax.random.choice(key, K, (data.shape[0],))

    centers = compute_centers(data, partition, K)
    return centers, partition
