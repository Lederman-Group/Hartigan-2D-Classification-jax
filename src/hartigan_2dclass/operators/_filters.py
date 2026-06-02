from typing_extensions import override

import jax
import jax.numpy as jnp
from cryojax.jax_util import FloatLike
from cryojax.ndimage import AbstractFilter
from jaxtyping import Array, Float, Inexact


class LowpassFilter(AbstractFilter, strict=True):
    """Apply a low-pass filter to an image or volume, with
    a cosine soft-edge.
    """

    array: Inexact[Array, "y_dim x_dim"] | Inexact[Array, "z_dim y_dim x_dim"]

    def __init__(
        self,
        frequency_grid_in_angstroms_or_pixels: (
            Float[Array, "y_dim x_dim 2"] | Float[Array, "z_dim y_dim x_dim 3"]
        ),
        frequency_cutoff: FloatLike,
        grid_spacing: FloatLike = 1.0,
        rolloff_width_fraction: FloatLike = 0.05,
    ):
        """**Arguments:**

        - `frequency_grid_in_angstroms_or_pixels`:
            The frequency grid of the image or volume.
        - `frequency_cutoff`:
            The cutoff frequency in angstroms or pixels, depending on the units of
            `frequency_grid_in_angstroms_or_pixels`.
        - `grid_spacing`:
            The pixel or voxel size of `frequency_grid_in_angstroms_or_pixels`.
        - `rolloff_width_fraction`:
            The rolloff width as a fraction of `frequency_cutoff`.
            By default, ``0.05``.
        """
        self.array = _compute_lowpass_filter(
            frequency_grid_in_angstroms_or_pixels,
            jnp.asarray(grid_spacing),
            jnp.asarray(frequency_cutoff),
            jnp.asarray(rolloff_width_fraction),
        )

    @override
    def get(self) -> Inexact[Array, "y_dim x_dim"] | Inexact[Array, "z_dim y_dim x_dim"]:
        return self.array


class BandpassFilter(AbstractFilter, strict=True):
    """Apply a band-pass filter to an image or volume, with
    a cosine soft-edge.
    """

    array: Inexact[Array, "y_dim x_dim"] | Inexact[Array, "z_dim y_dim x_dim"]

    def __init__(
        self,
        frequency_grid_in_angstroms_or_pixels: (
            Float[Array, "y_dim x_dim 2"] | Float[Array, "z_dim y_dim x_dim 3"]
        ),
        low_frequency_cutoff: FloatLike,
        high_frequency_cutoff: FloatLike,
        grid_spacing: FloatLike = 1.0,
        rolloff_width_fraction: FloatLike = 0.05,
    ):
        """**Arguments:**

        - `frequency_grid_in_angstroms_or_pixels`:
            The frequency grid of the image or volume.
        - `low_frequency_cutoff`:
            The low cutoff frequency in angstroms or pixels, depending on the units of
            `frequency_grid_in_angstroms_or_pixels`.
        - `high_frequency_cutoff`:
            The high cutoff frequency in angstroms or pixels, depending on the units of
            `frequency_grid_in_angstroms_or_pixels`.
        - `grid_spacing`:
            The pixel or voxel size of `frequency_grid_in_angstroms_or_pixels`.
        - `rolloff_width_fraction`:
            The rolloff width as a fraction of the difference between
            `high_frequency_cutoff` and `low_frequency_cutoff`.
            By default, ``0.05``.
        """
        self.array = _compute_bandpass_filter(
            frequency_grid_in_angstroms_or_pixels,
            jnp.asarray(low_frequency_cutoff),
            jnp.asarray(high_frequency_cutoff),
            jnp.asarray(grid_spacing),
            jnp.asarray(rolloff_width_fraction),
        )

    @override
    def get(self) -> Inexact[Array, "y_dim x_dim"] | Inexact[Array, "z_dim y_dim x_dim"]:
        return self.array


def _compute_lowpass_filter(
    frequency_grid: Float[Array, "y_dim x_dim 2"] | Float[Array, "z_dim y_dim x_dim 3"],
    grid_spacing: Float[Array, ""],
    frequency_cutoff: Float[Array, ""],
    rolloff_width_fraction: Float[Array, ""],
) -> Float[Array, "y_dim x_dim"] | Float[Array, "z_dim y_dim x_dim"]:
    rolloff_width = rolloff_width_fraction * (frequency_cutoff / grid_spacing)

    radial_frequency_grid = jnp.linalg.norm(frequency_grid, axis=-1)

    def compute_filter_at_frequency(radial_frequency):
        return jnp.where(
            radial_frequency <= frequency_cutoff,
            1.0,
            jnp.where(
                radial_frequency > frequency_cutoff + rolloff_width,
                0.0,
                0.5
                * (
                    1
                    + jnp.cos(
                        jnp.pi * (radial_frequency - frequency_cutoff) / rolloff_width
                    )
                ),
            ),
        )

    compute_filter = (
        jax.vmap(jax.vmap(compute_filter_at_frequency))
        if radial_frequency_grid.ndim == 2
        else jax.vmap(jax.vmap(jax.vmap(compute_filter_at_frequency)))
    )

    return compute_filter(radial_frequency_grid)


def _compute_bandpass_filter(
    frequency_grid: Float[Array, "y_dim x_dim 2"] | Float[Array, "z_dim y_dim x_dim 3"],
    grid_spacing: Float[Array, ""],
    low_frequency_cutoff: Float[Array, ""],
    high_frequency_cutoff: Float[Array, ""],
    rolloff_width_fraction: Float[Array, ""],
) -> Float[Array, "y_dim x_dim"] | Float[Array, "z_dim y_dim x_dim"]:
    rolloff_width_low = rolloff_width_fraction * (low_frequency_cutoff / grid_spacing)
    rolloff_width_high = rolloff_width_fraction * (high_frequency_cutoff / grid_spacing)

    radial_frequency_grid = jnp.linalg.norm(frequency_grid, axis=-1)

    def compute_filter_at_frequency(radial_frequency):
        # High-pass edge: ramp up from 0 to 1 around low_frequency_cutoff
        highpass = jnp.where(
            radial_frequency >= low_frequency_cutoff,
            1.0,
            jnp.where(
                radial_frequency < low_frequency_cutoff - rolloff_width_low,
                0.0,
                0.5
                * (
                    1
                    - jnp.cos(
                        jnp.pi
                        * (radial_frequency - (low_frequency_cutoff - rolloff_width_low))
                        / rolloff_width_low
                    )
                ),
            ),
        )
        # Low-pass edge: ramp down from 1 to 0 around high_frequency_cutoff
        lowpass = jnp.where(
            radial_frequency <= high_frequency_cutoff,
            1.0,
            jnp.where(
                radial_frequency > high_frequency_cutoff + rolloff_width_high,
                0.0,
                0.5
                * (
                    1
                    + jnp.cos(
                        jnp.pi
                        * (radial_frequency - high_frequency_cutoff)
                        / rolloff_width_high
                    )
                ),
            ),
        )
        return highpass * lowpass

    compute_filter = (
        jax.vmap(jax.vmap(compute_filter_at_frequency))
        if radial_frequency_grid.ndim == 2
        else jax.vmap(jax.vmap(jax.vmap(compute_filter_at_frequency)))
    )

    return compute_filter(radial_frequency_grid)
