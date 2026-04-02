import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, Int


class KMeansSolution(eqx.Module):
    centers: Float[Array, "K d"]
    labels: Int[Array, " n"]
    loss: Float[Array, " "]
    n_iterations: Int[Array, " "]

    def transform(self, data: Float[Array, "n d"]) -> Int[Array, " n"]:
        """
        Assign each data point to the nearest center.

        **Arguments:**
            data: The data to cluster, shape (n, d).
        **Returns:**
            labels: The cluster labels for each data point, shape (n,).
        """
        return assign_clusters(self.centers, data)


def compute_loss(
    data: Float[Array, "n d"],
    centers: Float[Array, "K d"],
    labels: Int[Array, " n"],
) -> Float[Array, " "]:
    """
    Compute the loss function for k-means clustering.

    **Arguments:**
        data: The data to cluster, shape (n, d).
        centers: The centers of the clusters, shape (K, d).
        labels: The cluster labels for each data point, shape (n,).
    **Returns:**
        loss: The loss function value.
    """
    return jnp.sum(jnp.abs(data - centers[labels]) ** 2)


def assign_clusters(
    centers: Float[Array, "K d"], data: Float[Array, "n d"]
) -> Int[Array, " n"]:
    """
    Assign each data point to the nearest center.

    **Arguments:**
        centers: The centers of the clusters, shape (K, d).
        data: The data to cluster, shape (n, d).
    **Returns:**
        labels: The cluster labels for each data point, shape (n,).
    """
    distances = jnp.linalg.norm(data[:, None, :] - centers[None, :, :], axis=-1)
    return jnp.argmin(distances, axis=1)


@eqx.filter_vmap(in_axes=(0, None, None))
def _compute_center(cluster, data, labels):
    num = jnp.sum(
        data,
        axis=0,
        where=jnp.where(labels == cluster, True, False)[:, None],
    )
    den = jnp.sum(jnp.where(labels == cluster, True, False)) + 1e-16
    return num / den


def compute_centers(
    data: Float[Array, "n d"],
    labels: Int[Array, " n"],
    n_clusters: Int[Array, ""] | int,
) -> Float[Array, "K d"]:
    """
    Update the centers of the clusters, given the data and cluster labels.

    **Arguments:**
        data: The data to cluster, shape (n, d).
        labels: The cluster labels for each data point, shape (n,).
        n_clusters: The number of clusters.
    **Returns:**
        centers: The updated centers, shape (K, d).
    """

    return _compute_center(jnp.arange(n_clusters), data, labels)


def compute_centers_in_place(
    centers: Float[Array, "K d"], data: Float[Array, "n d"], labels: Int[Array, " n"]
):
    return _compute_center(jnp.arange(centers.shape[0]), data, labels)
