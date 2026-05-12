import cryojax.ndimage as cxim
import equinox as eqx
import jax
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float

from hartigan_2dclass.operators import PhaseShiftFFT, RotateFFT

from ._utility_classes import Class2DAverage, Class2DCarry, Class2DData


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

    def __call__(
        self,
        data: Class2DData,
        carry: Class2DCarry,
        image_config: BasicImageConfig,
        *,
        centers_rhs: bool = False,
        n_images_in_parallel: int = 1,
    ) -> Class2DCarry:
        frequency_grid = image_config.get_frequency_grid(full=True, physical=False)

        assigned_angles = carry.angles[
            jnp.arange(data.images_fft.shape[0]), carry.assignments
        ]
        assigned_shifts = carry.shifts[
            jnp.arange(data.images_fft.shape[0]), carry.assignments
        ]

        # print("Adjoint images")
        adj_images = _adj_rotate_and_translate_image_batch(
            data.ctfs * data.images_fft,
            assigned_angles,
            assigned_shifts,
            frequency_grid,
            n_images_in_parallel=n_images_in_parallel,
        )

        # print("Adjoint ctfs^2")
        adj_ctfs2 = _adj_rotate_image_batch(
            jnp.abs(data.ctfs) ** 2,
            assigned_angles,
            frequency_grid,
            n_images_in_parallel=n_images_in_parallel,
        )

        # print("averaging")
        class_averages, centers_of_mass = filter_bmap(
            lambda x: _compute_class_avg(
                adj_images,
                carry.assignments,
                adj_ctfs2,
                x,
                self.image_config,
                centers_rhs,
            ),
            xs=jnp.arange(self.n_classes),
            batch_size=1,
        )

        shifts = carry.shifts + centers_of_mass[None, ...]

        return Class2DCarry(
            class_averages=class_averages,
            angles=carry.angles,
            shifts=shifts,
            assignments=carry.assignments,
        )


@eqx.filter_vmap(in_axes=(0, 0, 0, None))
def _adj_rotate_and_translate_image(
    image_fft: Complex[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    frequency_grid: Float[Array, "y_dim x_dim 2"],
) -> Complex[Array, "y_dim x_dim"]:
    shift_op = PhaseShiftFFT(offset=shift, frequency_grid=frequency_grid)
    transf_image = shift_op.adj_mv(image_fft)

    rotation_op = RotateFFT(angle, frequency_grid, dtype=transf_image.dtype)
    transf_image = rotation_op.adj_mv(transf_image)

    return transf_image


def _adj_rotate_and_translate_image_batch(
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    angles: Float[Array, " n_images"],
    shifts: Float[Array, "n_images 2"],
    frequency_grid: Float[Array, "y_dim x_dim 2"],
    n_images_in_parallel: int,
) -> Complex[Array, "n_images y_dim x_dim"]:
    return filter_bmap(
        lambda x: _adj_rotate_and_translate_image(x[0], x[1], x[2], frequency_grid),
        (images_fft, angles, shifts),
        batch_size=n_images_in_parallel,
    )


@eqx.filter_vmap(in_axes=(0, 0, None))
def _adj_rotate_image(
    image_fft: Complex[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    frequency_grid: Float[Array, "y_dim x_dim 2"],
) -> Complex[Array, "y_dim x_dim"]:
    rotation_op = RotateFFT(angle, frequency_grid, dtype=image_fft.dtype)
    transf_image = rotation_op.adj_mv(image_fft)

    return transf_image


def _adj_rotate_image_batch(
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    angles: Float[Array, " n_images"],
    frequency_grid: Float[Array, "y_dim x_dim 2"],
    n_images_in_parallel: int,
) -> Complex[Array, "n_images y_dim x_dim"]:
    return filter_bmap(
        lambda x: _adj_rotate_image(x[0], x[1], frequency_grid),
        (images_fft, angles),
        batch_size=n_images_in_parallel,
    )


@eqx.filter_jit
@eqx.filter_vmap(in_axes=(None, None, None, 0, None, None), out_axes=(0, 0))
def _compute_class_avg(
    adj_images, assignments, adj_ctfs2, cluster_idx, image_config, centers_rhs
) -> tuple[Class2DAverage, Float[Array, "2"]]:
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

    coordinate_grid = image_config.get_coordinate_grid(physical=False)
    frequency_grid = image_config.get_frequency_grid(full=True, physical=False)

    class_avg = _safe_divide(class_avg_rhs, class_avg_lhs)

    if centers_rhs:
        com = _compute_image_com(class_avg, coordinate_grid=coordinate_grid)
        class_avg_rhs = _center_image(
            class_avg_rhs,
            center_of_mass=com,
            frequency_grid=frequency_grid,
        )

    else:
        com = jnp.zeros(2)

    return Class2DAverage(lhs=class_avg_lhs, rhs=class_avg_rhs), com


def _safe_divide(
    numerator: Complex[Array, "y_dim x_dim"], denominator: Complex[Array, "y_dim x_dim"]
) -> Complex[Array, "y_dim x_dim"]:
    return jax.lax.cond(
        jnp.isclose(denominator, 0.0).all(),
        lambda: jnp.zeros_like(numerator),
        lambda: numerator / (denominator + 1e-6),
    )


def _compute_image_com(
    image_fft: Complex[Array, "y_dim x_dim"],
    coordinate_grid: Float[Array, "y_dim x_dim 2"],
) -> Float[Array, "2"]:
    image = -cxim.ifftn(image_fft).real
    image = jnp.maximum(image, -0.3 * image.max())
    weights = jnp.maximum(image, 0.0)

    # weights = (image * jnp.conj(image)).real

    total_weight = weights.sum()
    safe_weight = jnp.where(total_weight > 1e-8, total_weight, 1.0)

    x_center = (weights * coordinate_grid[..., 0]).sum() / safe_weight
    y_center = (weights * coordinate_grid[..., 1]).sum() / safe_weight

    return jnp.array([x_center, y_center])


@eqx.filter_jit
def _center_image(
    image_fft: Complex[Array, "y_dim x_dim"],
    center_of_mass: Float[Array, "2"],
    frequency_grid: Float[Array, "y_dim x_dim 2"],
) -> Complex[Array, "y_dim x_dim"]:
    x_center = center_of_mass[0]
    y_center = center_of_mass[1]

    shift_op = PhaseShiftFFT(jnp.array([-x_center, -y_center]), frequency_grid)
    return shift_op.mv(image_fft)
