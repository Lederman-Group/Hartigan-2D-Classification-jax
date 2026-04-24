from typing import ClassVar
from typing_extensions import override

import jax.numpy as jnp
from cryojax.jax_util import NDArrayLike
from cryojax.ndimage import AbstractImageTransform, FourierPhaseShifts
from jaxtyping import Array, Complex, Float


class PhaseShiftFFT(AbstractImageTransform, strict=True):
    """Apply a phase shift to an image in Fourier space, effectively
    applying an in-plane shift to the image in real space. Only square
    images are supported.

    !!! example "Apply a translation in real-space"

        ```python

        from cryojax.ndimage import PhaseShiftFFT, rfftn, irfftn

        offset_in_angstroms = jnp.array([50.0, -30.0])
        frequency_grid = ... # in angstroms
        fft = rfftn(...) # e.g., fft of a real 2D image

        shift_fn = PhaseShiftFFT(
            offset=offset_in_angstroms, frequency_grid=frequency_grid
        )

        shifted_fft = shift_fn(fft)
        shifted_image = irfftn(shifted_image_fft)
        ```
    """

    translation_operator: Complex[Array, "_ _ _"] | Complex[Array, "_ _"]

    is_real_space: ClassVar[bool] = False

    def __init__(
        self,
        offset: Float[NDArrayLike, "2"],
        frequency_grid: Float[NDArrayLike, "_ _ 2"],
    ):
        """**Arguments:**

        - `offset`: The offset by which to shift the image, in pixels or angstroms.
        - `frequency_grid`: The frequency grid in pixels or angstroms.
        """

        if not _is_square_fft_grid(frequency_grid):
            raise ValueError(
                "The `frequency_grid` argument to `PhaseShiftFFT` did not have a valid "
                f"shape {frequency_grid.shape}. `PhaseShiftFFT` only supports square "
                "images as input; you may have passed a grid that does not correspond "
                "to a square image."
            )
        compute_operator = FourierPhaseShifts(offset)
        self.translation_operator = compute_operator(
            jnp.asarray(frequency_grid, dtype=float)
        )

    @override
    def __call__(
        self, image: Complex[Array, "y_dim x_dim"] | Complex[Array, "z_dim y_dim x_dim"]
    ) -> Complex[Array, "y_dim x_dim"] | Complex[Array, "z_dim y_dim x_dim"]:
        """Apply the phase shift to the input image in Fourier space.

        **Arguments:**

        - `image`:
            The input image in Fourier space.

        **Returns:**

        The phase shifted image in Fourier space.
        """
        if image.shape != self.translation_operator.shape:
            raise ValueError(
                "The image passed to `PhaseShiftFFT` did not have a valid "
                f"shape. The shape of the image was {image.shape}, "
                "but that of the translation operator was "
                f"{self.translation_operator.shape}."
            )

        return image * self.translation_operator


def _is_square_fft_grid(grid, only_2d: bool = False):
    shape, dim = grid.shape, grid.shape[0]
    if only_2d:
        return shape == (dim, dim, 2)
    else:
        return shape in [(dim, dim, 2), (dim, dim, dim, 3)]
