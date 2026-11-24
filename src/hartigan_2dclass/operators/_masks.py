import abc
from typing_extensions import override

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Complex, Float


class AbstractMask(eqx.Module, strict=True):
    array: eqx.AbstractVar[Float[Array, "y_dim x_dim"]]

    @abc.abstractmethod
    def __call__(
        self, x: Float[Array, "y_dim x_dim"] | Complex[Array, "y_dim x_dim"]
    ) -> Float[Array, "y_dim x_dim"] | Complex[Array, "y_dim x_dim"]:
        raise NotImplementedError


class FourierMask(AbstractMask, strict=True):
    """Apply a mask defined in real space to objects in Fourier space"""

    array: Float[Array, "y_dim x_dim"]

    @override
    def __call__(self, x: Complex[Array, "y_dim x_dim"]) -> Complex[Array, "y_dim x_dim"]:
        return jnp.fft.rfftn(jnp.fft.irfftn(x) * self.array)


class RealMask(AbstractMask, strict=True):
    """Apply a mask defined in real space to objects in real space"""

    array: Float[Array, "y_dim x_dim"]

    @override
    def __call__(self, x: Float[Array, "y_dim x_dim"]) -> Float[Array, "y_dim x_dim"]:
        return x * self.array
