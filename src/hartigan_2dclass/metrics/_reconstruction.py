"""Intra-class reconstruction error in Fourier space."""

import equinox as eqx
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from jaxtyping import Array, Complex, Float, Int

from ..class2d._jax_util import _compute_mv
from ..operators import FourierMask


def compute_recon_errors(
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    centroids_fft: Complex[Array, "n_classes y_dim x_dim"],
    assignments: Int[Array, " n_images"],
    angles: Float[Array, "n_images n_classes"],
    mask_operator: FourierMask,
    frequency_grid: Float[Array, "y_dim x_dim 2"],
    n_images_in_parallel: int,
) -> Float[Array, " n_images"]:
    """Per-image squared reconstruction error.

    Computes ``||mask(y - CTF · R(θ) · μ_k)||²`` in Fourier space for each
    image ``y``, where ``k`` is the image's assigned class, ``θ`` is the
    best-fit in-plane rotation angle to that class, and ``CTF`` is the
    per-image contrast transfer function.

    Parameters
    ----------
    images_fft:
        Fourier-space images, shape ``(n_images, H, W)``.
    ctfs:
        Per-image CTF arrays, shape ``(n_images, H, W)``.
    centroids_fft:
        Fourier-space class averages, shape ``(n_classes, H, W)``.
    assignments:
        Cluster index for each image, shape ``(n_images,)``.
    angles:
        Best-fit angle from each image to each class,
        shape ``(n_images, n_classes)``.
    mask_operator:
        Fourier-space mask applied to the residual.
    frequency_grid:
        Frequency coordinate grid, shape ``(H, W, 2)``.
    n_images_in_parallel:
        Batch size for JAX ``filter_bmap``.

    Returns
    -------
    Float array of shape ``(n_images,)`` with one error value per image.
    """
    n_images = images_fft.shape[0]
    # Pick out the angle and centroid for each image's assigned class
    angles_assigned = angles[jnp.arange(n_images), assignments]  # (n_images,)
    centroids_assigned = centroids_fft[assignments]  # (n_images, H, W)

    @eqx.filter_vmap
    def _single_error(
        image: Complex[Array, "y_dim x_dim"],
        ctf: Float[Array, "y_dim x_dim"],
        angle: Float[Array, ""],
        centroid: Complex[Array, "y_dim x_dim"],
    ) -> Float[Array, ""]:
        diff = mask_operator(image - ctf * _compute_mv(angle, centroid, frequency_grid))
        return jnp.sum((diff * jnp.conj(diff)).real)

    return filter_bmap(
        lambda x: _single_error(x[0], x[1], x[2], x[3]),
        xs=(images_fft, ctfs, angles_assigned, centroids_assigned),
        batch_size=n_images_in_parallel,
    )
