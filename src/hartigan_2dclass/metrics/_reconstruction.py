"""Intra-class reconstruction error in Fourier space."""

import equinox as eqx
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float, Int

from ..operators import FourierMask, PhaseShiftFFT, RotateFFT


def compute_recon_errors(
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    centroids_fft: Complex[Array, "n_classes y_dim x_dim"],
    assignments: Int[Array, " n_images"],
    angles: Float[Array, "n_images n_classes"],
    shifts: Float[Array, "n_images n_classes 2"],
    mask_operator: FourierMask,
    image_config: BasicImageConfig,
    n_images_in_parallel: int,
) -> Float[Array, " n_images"]:
    """Per-image squared reconstruction error.

    Mirrors the distance formula used during classification:
    ``||mask(y - CTF · shift(mask(R(θ) · μ_k)))||²``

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
    shifts:
        Best-fit 2-D shift from each image to each class,
        shape ``(n_images, n_classes, 2)``.
    mask_operator:
        Fourier-space mask applied to the residual.
    image_config:
        Image configuration used to derive the frequency grid.
    n_images_in_parallel:
        Batch size for JAX ``filter_bmap``.

    Returns
    -------
    Float array of shape ``(n_images,)`` with one error value per image.
    """
    n_images = images_fft.shape[0]
    frequency_grid = image_config.get_frequency_grid(physical=False, full=True)

    angles_assigned = angles[jnp.arange(n_images), assignments]  # (n_images,)
    shifts_assigned = shifts[jnp.arange(n_images), assignments]  # (n_images, 2)
    centroids_assigned = centroids_fft[assignments]  # (n_images, H, W)

    @eqx.filter_vmap
    def _single_error(
        image: Complex[Array, "y_dim x_dim"],
        ctf: Float[Array, "y_dim x_dim"],
        angle: Float[Array, ""],
        shift: Float[Array, "2"],
        centroid: Complex[Array, "y_dim x_dim"],
    ) -> Float[Array, ""]:
        rotation_op = RotateFFT(
            rotation_angle=angle, frequency_grid=frequency_grid, dtype=centroid.dtype
        )
        shift_op = PhaseShiftFFT(
            offset=shift, frequency_grid=frequency_grid / image_config.pixel_size
        )
        transformed = rotation_op.mv(centroid)
        transformed = mask_operator(transformed)
        transformed = ctf * shift_op.mv(transformed)
        diff = mask_operator(image - transformed)
        return jnp.sum((diff * jnp.conj(diff)).real)

    return filter_bmap(
        lambda x: _single_error(x[0], x[1], x[2], x[3], x[4]),
        xs=(images_fft, ctfs, angles_assigned, shifts_assigned, centroids_assigned),
        batch_size=n_images_in_parallel,
    )
