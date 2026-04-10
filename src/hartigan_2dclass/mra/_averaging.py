import equinox as eqx
import jax
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from jaxtyping import Array, Float, Int

from hartigan_2dclass.operators import RealMask

from ._jax_util import _compute_adj_mv_batch


class MRAClassAverage(eqx.Module):
    class_average_lhs: Float[Array, "n_clusters y_dim x_dim"]
    class_average_rhs: Float[Array, "n_clusters y_dim x_dim"]

    def get(self, mask_operator: RealMask) -> Float[Array, "n_clusters y_dim x_dim"]:
        class_average = jax.lax.cond(
            jnp.isclose(self.class_average_lhs, 0.0).all(),
            lambda: jnp.zeros_like(self.class_average_rhs),
            lambda: self.class_average_rhs / (self.class_average_lhs + 1e-6),
        )
        return mask_operator(class_average)


class MRAAveraging(eqx.Module):
    """
    Class for computing the class averages of classes in Multi-Reference Alignment.

    In practice this class computes the right and left hand sides of the following
    equation for each cluster:

    $$ \left(\sum_{i} A_i^* A_i\right) \mu = \sum_{i} A_i^* y_i $$

    Where $A_i$ is the linear operator that applies the rotation corresponding to
    the assigned angle for image $i$, $y_i$ is the experimental image, and $\mu$ is
    the solution to the equation, i.e., the class average.

    In practice, the operators $A_i^* A_i$ are assumed to be diagonal,
    so the solution is computed by dividing the right hand side by the left hand side.
    """

    n_clusters: int
    coordinate_grid: Float[Array, "y_dim x_dim 2"]

    def __init__(
        self,
        n_clusters: int,
        coordinate_grid: Float[Array, "y_dim x_dim 2"],
    ):
        self.n_clusters = n_clusters
        self.coordinate_grid = coordinate_grid

    def __call__(
        self,
        images: Float[Array, "n_images y_dim x_dim"],
        angles: Float[Array, "n_images n_classes"],
        assignments: Int[Array, " n_images"],
        *,
        n_images_in_parallel: int = 1,
    ) -> MRAClassAverage:
        assigned_angles = angles[jnp.arange(images.shape[0]), assignments]

        # print("Adjoint images")
        adj_images = _compute_adj_mv_batch(
            assigned_angles,
            images,
            self.coordinate_grid,
            batch_size=n_images_in_parallel,
        )

        # print("Adjoint ctfs^2")
        denom_weights = _compute_adj_mv_batch(
            assigned_angles,
            jnp.ones(images.shape),
            self.coordinate_grid,
            batch_size=n_images_in_parallel,
        )

        # print("averaging")
        class_averages = filter_bmap(
            lambda x: _compute_class_avg(adj_images, assignments, denom_weights, x),
            xs=jnp.arange(self.n_clusters),
            batch_size=1,
        )

        return class_averages


@eqx.filter_vmap(in_axes=(None, None, None, 0))
def _compute_class_avg(
    adj_images: Float[Array, "n_images y_dim x_dim"],
    assignments: Int[Array, " n_images"],
    denom_weights: Float[Array, "n_images y_dim x_dim"],
    cluster_idx: int,
) -> MRAClassAverage:
    def _masked_sum_reduce():
        where_cluster = jnp.where(cluster_mask, True, False)[:, None, None]
        _class_avg_lhs = jnp.sum(
            denom_weights,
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
        lambda: (jnp.zeros_like(adj_images[0]), jnp.zeros_like(denom_weights[0])),
        _masked_sum_reduce,
    )
    return MRAClassAverage(
        class_average_lhs=class_avg_lhs,
        class_average_rhs=class_avg_rhs,
    )
