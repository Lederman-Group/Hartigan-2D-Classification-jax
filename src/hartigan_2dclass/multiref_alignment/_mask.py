import cryojax.ndimage as cxim
import equinox as eqx
from jaxtyping import Array, Float, Int


class MaskOperator(eqx.Module):
    mask: Int[Array, "y_dim x_dim"]

    def __call__(
        self, x: Float[Array, "y_dim x_dim"]
    ) -> Float[Array, "y_dim x_dim"]:
        return self.mask * x
