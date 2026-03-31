import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
from cryojax.jax_util import filter_bmap

from ._mask import MaskOperator
from ._jax_util import _compute_adj_mv_batch


class MRAAveraging(eqx.Module):
    """Class for computing the centroids of clusters in K-means clustering."""

    n_clusters: int
    coordinate_grid: Float[Array, "y_dim x_dim 2"]
    mask_operator: MaskOperator

    def __init__(self, n_clusters: int, coordinate_grid, mask_operator):
        self.n_clusters = n_clusters
        self.coordinate_grid = coordinate_grid
        self.mask_operator = mask_operator

    def __call__(self, images, angles, assignments, *, n_images_in_parallel=1):
        assigned_angles = angles[jnp.arange(images.shape[0]), assignments]

        #print("Adjoint images")
        adj_images = _compute_adj_mv_batch(
            assigned_angles,
            images,
            self.coordinate_grid,
            batch_size=n_images_in_parallel,
        )

        #print("Adjoint ctfs^2")
        denom_weights = _compute_adj_mv_batch(
            assigned_angles,
            jnp.ones(images.shape),
            self.coordinate_grid,
            batch_size=n_images_in_parallel,
        )

        #print("averaging")
        centroids, accum_denom_weights = filter_bmap(
            lambda x: _compute_centroid(
                adj_images, assignments, denom_weights, x
            ),
            xs=jnp.arange(self.n_clusters),
            batch_size=1,
        )

        centroids = eqx.filter_vmap(lambda x: self.mask_operator(x))(centroids)

        return centroids, accum_denom_weights


@eqx.filter_vmap(in_axes=(None, None, None, 0))
def _compute_centroid(adj_images, assignments, denom_weights, cluster_idx):
    def _compute_mean():
        where_cluster = jnp.where(cluster_mask, True, False)[:, None, None]
        num = jnp.sum(
            adj_images,
            axis=0,
            where=where_cluster,
        )
        den = jnp.sum(
            denom_weights,
            axis=0,
            where=where_cluster,
        )
        return num / (den + 1e-6), den

    cluster_mask = assignments == cluster_idx
    return jax.lax.cond(
        jnp.isclose(jnp.sum(cluster_mask), 0.0),
        lambda: (jnp.zeros_like(adj_images[0]), jnp.zeros_like(denom_weights[0])),
        _compute_mean,
    )
