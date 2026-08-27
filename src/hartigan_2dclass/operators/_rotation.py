import abc
from typing import Literal
from typing_extensions import override

import cryojax.ndimage as cxim
import equinox as eqx
import jax.numpy as jnp
import lineax as lx
from cryojax.jax_util import FloatLike, make_linear_operator, NDArrayLike

# from cryojax.ndimage import map_coordinates
from jax.scipy.ndimage import map_coordinates  # as jax_map_coordinates
from jaxtyping import Array, Complex, Float


class AbstractRotate(eqx.Module, strict=True):
    """Base class for rotation operators."""

    operator: eqx.AbstractVar[lx.FunctionLinearOperator]

    @abc.abstractmethod
    def mv(
        self, x: Float[Array, "y_dim x_dim"] | Complex[Array, "y_dim x_dim"]
    ) -> Float[Array, "y_dim x_dim"] | Complex[Array, "y_dim x_dim"]:
        return self.operator.mv(x)

    @abc.abstractmethod
    def adj_mv(
        self, x: Float[Array, "y_dim x_dim"] | Complex[Array, "y_dim x_dim"]
    ) -> Float[Array, "y_dim x_dim"] | Complex[Array, "y_dim x_dim"]:
        return self.operator.adj_mv(x)


class RotateFFT(AbstractRotate, strict=True):
    """Rotate an image in Fourier space. This corresponds to a rotation
    in real space as well.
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
        mode: Literal["constant", "nearest", "wrap", "reflect", "mirror"] = "wrap",
        cval: float | complex = 0.0,
        applies_fftshift_phase: bool = True,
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
        - `applies_fftshift_phase`: Whether the input carries the `(-1)^(kx+ky)`
            modulation of `jnp.fft.fftn` applied to a real-space array whose
            content is centred in the box. This is the case for `images_fft` and
            for class averages, and the modulation must be divided out before
            interpolating (and put back afterwards), otherwise the interpolation
            is resampling the fastest-oscillating signal the grid can hold.
            Set to `False` for quantities defined directly in Fourier space --
            a CTF, a CTF^2, a whitening filter -- which are smooth in `k` and
            already correspond to a centred real-space kernel. Multiplying those
            by the phase *introduces* the modulation and destroys the rotation.

        """
        assert order in (0, 1), "Only order 0 and 1 are supported."
        frequency_grid = jnp.asarray(frequency_grid) * jnp.asarray(pixel_size)
        self.operator, _ = make_linear_operator(
            fn=lambda x: _rotate_fft_image(
                x,
                rotation_angle=rotation_angle,
                frequency_grid=frequency_grid,
                order=order,
                mode=mode,
                cval=cval,
                applies_fftshift_phase=applies_fftshift_phase,
            ),
            args=jnp.zeros(frequency_grid.shape[:2], dtype=dtype),
            where_vector=lambda x: x,
        )

    @override
    def mv(self, x: Complex[Array, "y_dim x_dim"]) -> Complex[Array, "y_dim x_dim"]:
        """Rotate the input image in Fourier space.

        **Arguments:**
        - `x`:
            The input image in Fourier space.

        **Returns:**
            The rotated image in Fourier space.
        """
        return self.operator.mv(x)

    @override
    def adj_mv(self, x: Complex[Array, "y_dim x_dim"]) -> Complex[Array, "y_dim x_dim"]:
        """Adjoint rotation of the input image in Fourier space.

        **Arguments:**
        - `x`: The input image in Fourier space.

        **Returns:**
            The adjoint rotated image in Fourier space.
        """
        return lx.conj(self.operator.T).mv(x)


def _rotate_fft_image(
    fft_image: Complex[Array, "y_dim x_dim"],
    rotation_angle: FloatLike,
    frequency_grid: Float[Array, "y_dim x_dim 2"],
    order: Literal[0, 1],
    mode: Literal["constant", "nearest", "wrap", "reflect", "mirror"],
    cval: float | complex,
    applies_fftshift_phase: bool = True,
) -> Complex[Array, "y_dim x_dim"]:
    shift_axes = (0, 1)

    # Shift images and grid so that zero is in center. The `(-1)^(kx+ky)` phase
    # converts `jnp.fft.fftn(x)` into `jnp.fft.fftn(jnp.fft.ifftshift(x))`, i.e.
    # it moves the real-space origin to the centre of the box so that the
    # interpolated quantity is smooth in `k`. Quantities that live in Fourier
    # space to begin with (CTFs, filters) are already smooth and must not be
    # modulated -- see `applies_fftshift_phase`.
    if applies_fftshift_phase:
        fftshift_phase = cxim.make_fftshift_phase(
            fft_image.shape, axes=shift_axes, outputs_rfft=False
        )
    else:
        fftshift_phase = jnp.ones((), dtype=fft_image.dtype)
    fourier_image_c = jnp.fft.fftshift(fft_image * fftshift_phase, axes=shift_axes)
    frequency_grid_c = jnp.fft.fftshift(frequency_grid, axes=shift_axes)

    # Rotate the grid
    rotation_matrix = _get_rotation_matrix(rotation_angle)
    rotated_grid = frequency_grid_c @ rotation_matrix

    # Interpolate at new coordinates
    logical_grid = _frequencies_to_indices(rotated_grid)
    k_x, k_y = jnp.transpose(logical_grid, axes=[2, 0, 1])
    # rotated_image_c = map_coordinates(
    #     fourier_image_c, (k_y, k_x), order=order, mode=mode, cval=cval
    # )
    rotated_image = map_coordinates(
        fourier_image_c, (k_y, k_x), order=order, mode=mode, cval=cval
    )
    # Shift back and return
    rotated_image = jnp.fft.ifftshift(rotated_image, axes=shift_axes)

    return rotated_image * fftshift_phase


def _get_rotation_matrix(angle):
    angle = jnp.deg2rad(angle)
    c, s = jnp.cos(angle), jnp.sin(angle)
    return jnp.array([[c, -s], [s, c]])


def _frequencies_to_indices(freqs):
    dim = freqs.shape[0]
    return dim * freqs + dim // 2
