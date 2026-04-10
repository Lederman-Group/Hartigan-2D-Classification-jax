import equinox as eqx
import jax
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from jaxtyping import Array, Complex, Float, Int

from ._jax_util import _compute_adj_mv_batch


class Class2DAveraging(eqx.Module):
    """
    Class for computing the class averages of classes in Cryo-EM 2D classification.

    In practice this class computes the right and left hand sides of the following
    equation for each cluster:

    $$ \left(\sum_{i} A_i^* A_i\right) \mu = \sum_{i} A_i^* y_i $$

    Where $A_i$ is the linear operator that applies the CTF and rotation corresponding to
    the assigned angle for image $i$, $y_i$ is the image with CTF applied, and $\mu$ is
    the solution to the equation, i.e., the class average.

    In practice, the operators $A_i^* A_i$ are assumed to be diagonal in Fourier space,
    so the solution is computed by dividing the right hand side by the left hand side.
    """

    n_clusters: int
    frequency_grid: Float[Array, "y_dim x_dim 2"]

    def __init__(self, n_clusters: int, frequency_grid: Float[Array, "y_dim x_dim 2"]):
        self.n_clusters = n_clusters
        self.frequency_grid = frequency_grid

    def __call__(
        self,
        images_fft: Complex[Array, "y_dim x_dim"],
        angles: Float[Array, "n_images n_classes"],
        ctfs: Float[Array, "n_images y_dim x_dim"],
        assignments: Int[Array, " n_images"],
        *,
        n_images_in_parallel: int = 1,
    ):
        assigned_angles = angles[jnp.arange(images_fft.shape[0]), assignments]

        # print("Adjoint images")
        adj_images = _compute_adj_mv_batch(
            assigned_angles,
            ctfs * images_fft,
            self.frequency_grid,
            batch_size=n_images_in_parallel,
        )

        # print("Adjoint ctfs^2")
        adj_ctfs2 = _compute_adj_mv_batch(
            assigned_angles,
            jnp.abs(ctfs) ** 2,
            self.frequency_grid,
            batch_size=n_images_in_parallel,
        )

        # print("averaging")
        class_avg_lhs, class_avg_rhs = filter_bmap(
            lambda x: _compute_class_avg(adj_images, assignments, adj_ctfs2, x),
            xs=jnp.arange(self.n_clusters),
            batch_size=1,
        )

        return class_avg_lhs, class_avg_rhs


@eqx.filter_jit
@eqx.filter_vmap(in_axes=(None, None, None, 0))
def _compute_class_avg(adj_images, assignments, adj_ctfs2, cluster_idx):
    def _masked_sum_reduce():
        where_cluster = jnp.where(cluster_mask, True, False)[:, None, None]
        _class_avg_lhs = jnp.sum(
            adj_ctfs2,
            axis=0,
            where=where_cluster,
        )
        _class_avg_rhs = jnp.sum(
            adj_images,
            axis=0,
            where=where_cluster,
        )
        return _class_avg_lhs, _class_avg_rhs

    cluster_mask = assignments == cluster_idx

    class_avg_lhs, class_avg_rhs = jax.lax.cond(
        jnp.isclose(jnp.sum(cluster_mask), 0.0),
        lambda: (jnp.zeros_like(adj_images[0]), jnp.zeros_like(adj_ctfs2[0])),
        _masked_sum_reduce,
    )
    return class_avg_lhs, class_avg_rhs
