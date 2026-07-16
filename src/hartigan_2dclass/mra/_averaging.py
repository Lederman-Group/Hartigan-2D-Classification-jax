import cryojax.ndimage as cxim
import equinox as eqx
import jax
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Float, Int

from hartigan_2dclass.operators import PhaseShiftFFT, RealMask, Rotate


class MRAClassAverage(eqx.Module):
    lhs: Float[Array, "n_clusters y_dim x_dim"]
    rhs: Float[Array, "n_clusters y_dim x_dim"]

    def get(
        self,
        mask_operator: RealMask,
        image_config: BasicImageConfig,
        centers_image: bool = False,
        filter: cxim.AbstractFourierOperator | None = None,
    ) -> Float[Array, "n_clusters y_dim x_dim"]:
        class_average = jax.lax.cond(
            jnp.isclose(self.lhs, 0.0).all(),
            lambda: jnp.zeros_like(self.rhs),
            lambda: self.rhs / (self.lhs + 1e-6),
        )
        if centers_image:
            class_average = _center_image(
                class_average,
                image_config.get_coordinate_grid(physical=False),
                image_config.get_frequency_grid(full=False, physical=False),
            )
        if filter is not None:
            class_average = cxim.irfftn(filter(cxim.rfftn(class_average)))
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
    frequency_grid: Float[Array, "y_dim x_dim 2"]

    def __init__(self, n_clusters: int, image_config: BasicImageConfig):
        self.n_clusters = n_clusters
        self.coordinate_grid = image_config.get_coordinate_grid(physical=False)
        self.frequency_grid = image_config.get_frequency_grid(full=False, physical=False)

    def __call__(
        self,
        images: Float[Array, "n_images y_dim x_dim"],
        angles: Float[Array, "n_images n_classes"],
        shifts: Float[Array, "n_images n_classes 2"],
        assignments: Int[Array, " n_images"],
        *,
        n_images_in_parallel: int = 1,
    ) -> MRAClassAverage:
        assigned_angles = angles[jnp.arange(images.shape[0]), assignments]
        assigned_shifts = shifts[jnp.arange(shifts.shape[0]), assignments]

        # print("Adjoint images")
        adj_images = _adj_rotate_and_translate_image_batch(
            images,
            assigned_angles,
            assigned_shifts,
            self.frequency_grid,
            self.coordinate_grid,
            n_images_in_parallel=n_images_in_parallel,
        )

        # print("Adjoint ctfs^2")
        denom_weights = _adj_rotate_and_translate_image_batch(
            jnp.ones(images.shape),
            assigned_angles,
            assigned_shifts,
            self.frequency_grid,
            self.coordinate_grid,
            n_images_in_parallel=n_images_in_parallel,
        )

        # print("averaging")
        class_averages = filter_bmap(
            lambda x: _compute_class_avg(adj_images, assignments, denom_weights, x),
            xs=jnp.arange(self.n_clusters),
            batch_size=1,
        )

        return class_averages


@eqx.filter_vmap(in_axes=(0, 0, 0, None, None))
def _adj_rotate_and_translate_image(
    image: Float[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    frequency_grid: Float[Array, "y_dim x_dim 2"],
    coordinate_grid: Float[Array, "y_dim x_dim 2"],
) -> Float[Array, "y_dim x_dim"]:
    rotation_op = Rotate(angle, coordinate_grid, dtype=image.dtype)
    shift_op = PhaseShiftFFT(offset=shift, frequency_grid=frequency_grid)

    transf_image = cxim.irfftn(shift_op.adj_mv(cxim.rfftn(image)))
    # transf_image = image
    transf_image = rotation_op.adj_mv(transf_image)

    return transf_image


def _adj_rotate_and_translate_image_batch(
    images: Float[Array, "n_images y_dim x_dim"],
    angles: Float[Array, " n_images"],
    shifts: Float[Array, "n_images 2"],
    frequency_grid: Float[Array, "y_dim x_dim 2"],
    coordinate_grid: Float[Array, "y_dim x_dim 2"],
    n_images_in_parallel: int,
) -> Float[Array, "n_images y_dim x_dim"]:
    return filter_bmap(
        lambda x: _adj_rotate_and_translate_image(
            x[0], x[1], x[2], frequency_grid, coordinate_grid
        ),
        (images, angles, shifts),
        batch_size=n_images_in_parallel,
    )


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
        lhs=class_avg_lhs,
        rhs=class_avg_rhs,
    )


@eqx.filter_jit
def _center_image(
    image: Float[Array, "y_dim x_dim"],
    coordinate_grid: Float[Array, "y_dim x_dim 2"],
    frequency_grid: Float[Array, "y_dim x_dim 2"],
) -> Float[Array, "y_dim x_dim"]:
    weights = image**2
    total_weight = weights.sum()
    safe_weight = jnp.where(total_weight > 1e-8, total_weight, 1.0)

    x_center = (weights * coordinate_grid[..., 0]).sum() / safe_weight
    y_center = (weights * coordinate_grid[..., 1]).sum() / safe_weight

    shift_op = PhaseShiftFFT(jnp.array([-x_center, -y_center]), frequency_grid)
    return cxim.irfftn(shift_op.mv(cxim.rfftn(image)))
