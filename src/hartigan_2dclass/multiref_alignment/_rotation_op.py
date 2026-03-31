from typing import Literal

import equinox as eqx
import jax.numpy as jnp
import lineax as lx
from cryojax.jax_util import FloatLike, make_linear_operator, NDArrayLike
from cryojax.ndimage import map_coordinates
from jaxtyping import Array, Float


class Rotate(eqx.Module, strict=True):
    """Rotate an image in Fourier space. This corresponds to a rotation
    in real space as well.

    **Example:**
    ```python

    from cryojax.ndimage import RotateFFT, fftn, ifftn

    coordinate_grid = ... # in pixels
    image = ... # e.g., a real 2D image

    rotation_op = RotateFFT(
        rotation_angle=45.0,
        coordinate_grid=coordinate_grid,
    )

    rotated_image_fft = rotation_op(fftn(image))
    rotated_image = ifftn(rotated_image_fft).real
    ```
    """

    operator: lx.FunctionLinearOperator

    def __init__(
        self,
        rotation_angle: FloatLike,
        coordinate_grid: Float[NDArrayLike, "y_dim x_dim 2"],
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
        - `coordinate_grid`: The frequency grid in pixels or angstroms.
        - `pixel_size`: The pixel size in angstroms. Should match `coordinate_grid`.
        - `order`: The interpolation order.
            See [`cryojax.ndimage.map_coordinates`] for details.
        - `mode`: The mode to use for points outside the boundaries.
            See [`cryojax.ndimage.map_coordinates`] for details.
        - `cval`: The constant value to use when `mode` is 'fill'.
            See [`cryojax.ndimage.map_coordinates`] for details.

        """
        assert order in (0, 1), "Only order 0 and 1 are supported."

        self.operator, _ = make_linear_operator(
            fn=lambda x: _rotate_image(
                x,
                rotation_angle=rotation_angle,
                coordinate_grid=jnp.asarray(coordinate_grid) / pixel_size,
                order=order,
                mode=mode,
                cval=cval,
            ),
            args=jnp.zeros(coordinate_grid.shape[:2], dtype=dtype),
            where_vector=lambda x: x,
        )

    def mv(self, image: Float[Array, "y_dim x_dim"]) -> Float[Array, "y_dim x_dim"]:
        """Rotate the input image in Fourier space.

        **Arguments:**
            image: The input image in Fourier space.

        **Returns:**
            The rotated image in Fourier space.
        """
        return self.operator.mv(image)

    def adj_mv(
        self, image: Float[Array, "y_dim x_dim"]
    ) -> Float[Array, "y_dim x_dim"]:
        """Adjoint rotation of the input image in Fourier space.

        **Arguments:**
            image: The input image in Fourier space.

        **Returns:**
            The adjoint rotated image in Fourier space.
        """
        return self.operator.T.mv(image)


def _rotate_image(
    image: Float[Array, "y_dim x_dim"],
    rotation_angle: FloatLike,
    coordinate_grid: Float[Array, "y_dim x_dim 2"],
    order: Literal[0, 1] = 1,
    mode: str = "fill",
    cval: float | complex = 0.0,
) -> Float[Array, "y_dim x_dim"]:

    # Rotate the grid
    rotation_matrix = _get_rotation_matrix(
        rotation_angle, "object"
    )
    rotated_grid = coordinate_grid @ rotation_matrix
    rotated_grid = rotated_grid + rotated_grid.shape[0] // 2
    # Interpolate at new coordinates
    
    k_x, k_y = jnp.transpose(rotated_grid, axes=[2, 0, 1])
    rotated_image = map_coordinates(
        image, (k_y, k_x), order=order, mode=mode, cval=cval
    )

    return rotated_image

def _get_rotation_matrix(angle, convention):
    if convention == "object":
        angle *= -1.0
    angle = jnp.deg2rad(angle)
    c, s = jnp.cos(angle), jnp.sin(angle)
    return jnp.array([[c, -s], [s, c]])