import equinox as eqx
import jax
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from jaxtyping import Array, Complex, Float, Int

from hartigan_2dclass.operators import FourierMask

from ._jax_util import _compute_adj_mv_batch


class Class2DAverage(eqx.Module):
    lhs: Complex[Array, "y_dim x_dim"]
    rhs: Complex[Array, "y_dim x_dim"]

    def get(self, mask_operator: FourierMask) -> Complex[Array, "y_dim x_dim"]:
        class_average = jax.lax.cond(
            jnp.isclose(self.lhs, 0.0).all(),
            lambda: jnp.zeros_like(self.rhs),
            lambda: self.rhs / (self.lhs + 1e-6),
        )
        return mask_operator(class_average)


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

    n_classes: int
    frequency_grid: Float[Array, "y_dim x_dim 2"]

    def __init__(self, n_classes: int, frequency_grid: Float[Array, "y_dim x_dim 2"]):
        self.n_classes = n_classes
        self.frequency_grid = frequency_grid

    def __call__(
        self,
        images_fft: Complex[Array, "n_images y_dim x_dim"],
        ctfs: Float[Array, "n_images y_dim x_dim"],
        angles: Float[Array, "n_images n_classes"],
        assignments: Int[Array, " n_images"],
        *,
        n_images_in_parallel: int = 1,
    ) -> Class2DAverage:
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
        class_averages = filter_bmap(
            lambda x: _compute_class_avg(adj_images, assignments, adj_ctfs2, x),
            xs=jnp.arange(self.n_classes),
            batch_size=1,
        )

        return class_averages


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

    def _dummy_reduce():
        return jnp.zeros_like(adj_ctfs2[0]), jnp.zeros_like(adj_images[0])

    cluster_mask = assignments == cluster_idx

    class_avg_lhs, class_avg_rhs = jax.lax.cond(
        jnp.isclose(jnp.sum(cluster_mask), 0.0),
        _dummy_reduce,
        _masked_sum_reduce,
    )
    return Class2DAverage(lhs=class_avg_lhs, rhs=class_avg_rhs)
