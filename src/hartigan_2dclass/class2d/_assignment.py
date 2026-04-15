import equinox as eqx
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from jaxtyping import Array, Complex, Float, Int

from hartigan_2dclass.operators import FourierMask

from ._jax_util import _compute_mv


class BaseClassAssignment(eqx.Module):
    """Base class for cluster assignment in K-means clustering."""

    frequency_grid: eqx.AbstractVar[Float[Array, "y_dim x_dim 2"]]
    mask_operator: eqx.AbstractVar[FourierMask]


class LloydClusterAssigner(BaseClassAssignment):
    """Class for assigning clusters in K-means clustering using Lloyd's algorithm."""

    frequency_grid: Float[Array, "y_dim x_dim 2"]
    mask_operator: FourierMask

    def __call__(
        self,
        images: Complex[Array, "n_images y_dim x_dim"],
        ctfs: Float[Array, "n_images y_dim x_dim"],
        angles: Float[Array, "n_images n_classes"],
        class_averages_as_array: Complex[Array, "n_classes y_dim x_dim"],
        *,
        n_images_in_parallel: int = 1,
    ) -> Int[Array, " n_images"]:
        return _compute_lloyd_assignments(
            images,
            ctfs,
            angles,
            class_averages_as_array,
            self.frequency_grid,
            self.mask_operator,
            n_images_in_parallel=n_images_in_parallel,
        )


@eqx.filter_jit
def _compute_lloyd_assignments(
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    angles: Float[Array, "n_images n_classes"],
    centroids: Complex[Array, "n_classes y_dim x_dim"],
    frequency_grid: Float[Array, "y_dim x_dim 2"],
    mask_op: FourierMask,
    n_images_in_parallel: int,
):
    @eqx.filter_vmap(in_axes=(0, 0, 0, None))
    @eqx.filter_vmap(in_axes=(None, None, 0, 0))
    def _compute_distance(image, ctf, angle, centroid):
        # diff_image = image - mask_op(ctf * _compute_mv(angle, centroid, frequency_grid))
        diff_image = mask_op(image - ctf * _compute_mv(angle, centroid, frequency_grid))
        return jnp.sum((diff_image * jnp.conj(diff_image)).real)

    distances = filter_bmap(
        lambda x: _compute_distance(x[0], x[1], x[2], centroids),
        xs=(images_fft, ctfs, angles),
        batch_size=n_images_in_parallel,
    )
    return jnp.argmin(distances, axis=1)
