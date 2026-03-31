import cryojax.ndimage as cxim
import equinox as eqx
from jaxtyping import Array, Complex, Int, Float


class MaskOperator(eqx.Module):
    mask: Int[Array, "y_dim x_dim"]

    def __call__(
        self, x: Complex[Array, "y_dim x_dim"]
    ) -> Complex[Array, "y_dim x_dim"]:
        return cxim.fftn(self.mask * cxim.ifftn(x, axes=(-2, -1)), axes=(-2, -1))

    def apply_to_real_image(self, x: Float[Array, "y_dim x_dim"]) -> Float[Array, "y_dim x_dim"]:
        return self.mask * x
