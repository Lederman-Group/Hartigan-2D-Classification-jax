import jax.numpy as jnp
from jaxtyping import Array, Inexact


def safe_divide(
    numerator: Inexact[Array, " ..."], denominator: Inexact[Array, " ..."]
) -> Inexact[Array, " ..."]:
    inv_denominator = jnp.where(jnp.isclose(denominator, 0.0), 0.0, 1.0 / denominator)
    return numerator * inv_denominator
