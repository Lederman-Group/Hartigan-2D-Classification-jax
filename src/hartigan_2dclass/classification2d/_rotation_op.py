from typing import Any, Literal

import equinox as eqx
import jax.numpy as jnp
import lineax as lx
#from cryojax.experimental import make_linear_operator
from cryojax.jax_util import FloatLike, NDArrayLike, make_linear_operator
from cryojax.ndimage import map_coordinates
from cryojax.rotations import SO2
from jaxtyping import Array, Complex, Float


class RotateFFT(eqx.Module, strict=True):
    """Rotate an image in Fourier space. This corresponds to a rotation
    in real space as well.

    **Example:**
    ```python

    from cryojax.ndimage import RotateFFT, fftn, ifftn

    frequency_grid = ... # in pixels
    image = ... # e.g., a real 2D image

    rotation_op = RotateFFT(
        rotation_angle=45.0,
        frequency_grid=frequency_grid,
    )

    rotated_image_fft = rotation_op(fftn(image))
    rotated_image = ifftn(rotated_image_fft).real
    ```
    """

    operator: lx.FunctionLinearOperator

    def __init__(
        self,
        rotation_angle: FloatLike,
        frequency_grid: Float[NDArrayLike, "y_dim x_dim 2"],
        dtype,
        *,
        pixel_size: FloatLike = 1.0,
        order: Literal[0, 1] = 0,
        mode: str = "fill",
        cval: float | complex = 0.0,
    ):
        """
        **Arguments:**

        - `rotation_angle`: The angle by which to rotate the image, in degrees.
        - `frequency_grid`: The frequency grid in pixels or angstroms.
        - `pixel_size`: The pixel size in angstroms. Should match `frequency_grid`.
        - `order`: The interpolation order.
            See [`cryojax.ndimage.map_coordinates`] for details.
        - `mode`: The mode to use for points outside the boundaries.
            See [`cryojax.ndimage.map_coordinates`] for details.
        - `cval`: The constant value to use when `mode` is 'fill'.
            See [`cryojax.ndimage.map_coordinates`] for details.

        """
        assert order in (0, 1), "Only order 0 and 1 are supported."

        self.operator, _ = make_linear_operator(
            fn=lambda x: _rotate_fourier_image(
                x,
                rotation_angle=rotation_angle,
                frequency_grid=jnp.asarray(frequency_grid) * pixel_size,
                order=order,
                mode=mode,
                cval=cval,
            ),
            args=jnp.zeros(frequency_grid.shape[:2], dtype=dtype),
            where_vector=lambda x: x,
        )

    def mv(self, image: Complex[Array, "y_dim x_dim"]) -> Complex[Array, "y_dim x_dim"]:
        """Rotate the input image in Fourier space.

        **Arguments:**
            image: The input image in Fourier space.

        **Returns:**
            The rotated image in Fourier space.
        """
        return self.operator.mv(image)

    def adj_mv(
        self, image: Complex[Array, "y_dim x_dim"]
    ) -> Complex[Array, "y_dim x_dim"]:
        """Adjoint rotation of the input image in Fourier space.

        **Arguments:**
            image: The input image in Fourier space.

        **Returns:**
            The adjoint rotated image in Fourier space.
        """
        return lx.conj(self.operator.T).mv(image)


def _rotate_fourier_image(
    fourier_image: Complex[Array, "y_dim x_dim"],
    rotation_angle: FloatLike,
    frequency_grid: Float[Array, "y_dim x_dim 2"],
    order: Literal[0, 1] = 1,
    mode: str = "fill",
    cval: float | complex = 0.0,
) -> Complex[Array, "y_dim x_dim"]:
    # angle = jnp.deg2rad(rotation_angle)
    # c = jnp.cos(angle)
    # s = jnp.sin(angle)
    # rotation_matrix = jnp.array([[c, -s], [s, c]])

    # rotated_grid = frequency_grid @ rotation_matrix
    # N = rotated_grid.shape[1]
    # logical_frequency_coordinates = rotated_grid * N
    # k_y, k_x = jnp.transpose(logical_frequency_coordinates, axes=[2, 0, 1])

    # rotated_image = map_coordinates(
    #     fourier_image, (k_x, k_y), order=order, mode=mode, cval=cval
    # )
    # return rotated_image

    shift_axes = (0, 1)
    # Shift images and grid so that zero is in center

    fourier_image_c = jnp.fft.fftshift(fourier_image, axes=shift_axes)
    frequency_grid_c = jnp.fft.fftshift(frequency_grid, axes=shift_axes)
    # Rotate the grid
    rotation_matrix = _get_rotation_matrix(
        rotation_angle, "object"
    )
    rotated_grid = frequency_grid_c @ rotation_matrix
    # Interpolate at new coordinates
    logical_grid = _frequencies_to_indices(rotated_grid, False)
    k_x, k_y = jnp.transpose(logical_grid, axes=[2, 0, 1])
    rotated_image_c = map_coordinates(
        fourier_image_c, (k_y, k_x), order=order, mode=mode, cval=cval
    )
    # Shift back, ensure that rfft components are real-valued where they
    # should be, and return
    rotated_image = jnp.fft.ifftshift(rotated_image_c, axes=shift_axes)

    return rotated_image

def _get_rotation_matrix(angle, convention):
    if convention == "object":
        angle *= -1.0
    angle = jnp.deg2rad(angle)
    c, s = jnp.cos(angle), jnp.sin(angle)
    return jnp.array([[c, -s], [s, c]])

def _frequencies_to_indices(freqs, is_rfft):
    dim = freqs.shape[0]
    if is_rfft:
        freqsx, freqsy = freqs[..., 0], freqs[..., 1]
        return jnp.stack([freqsx * dim, freqsy * dim + dim // 2], axis=-1)
    else:
        return dim * freqs + dim // 2