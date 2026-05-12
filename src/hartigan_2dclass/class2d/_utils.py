import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Complex

from hartigan_2dclass.operators import FourierMask, LowpassFilter

from ._averaging import Class2DAverage


def _safe_divide(
    numerator: Complex[Array, "y_dim x_dim"], denominator: Complex[Array, "y_dim x_dim"]
) -> Complex[Array, "y_dim x_dim"]:
    return jax.lax.cond(
        jnp.isclose(denominator, 0.0).all(),
        lambda: jnp.zeros_like(numerator),
        lambda: numerator / (denominator + 1e-6),
    )


@eqx.filter_jit
def _compute_class_averages(
    class_average: Class2DAverage,
    mask: FourierMask | None,
    lp_filter: LowpassFilter | None,
) -> Complex[Array, "y_dim x_dim"]:
    class_average_array = _safe_divide(class_average.rhs, class_average.lhs)
    if lp_filter is not None:
        class_average_array = lp_filter(class_average_array)
    if mask is not None:
        class_average_array = mask(class_average_array)
    return class_average_array


def convert_class_averages_to_array(
    class_averages: Class2DAverage,
    *,
    mask: FourierMask | None = None,
    lp_filter: LowpassFilter | None = None,
) -> Complex[Array, "n_classes y_dim x_dim"]:
    if class_averages.lhs.ndim == 3:
        return eqx.filter_vmap(_compute_class_averages, in_axes=(0, None, None))(
            class_averages, mask, lp_filter
        )
    else:
        return _compute_class_averages(class_averages, mask, lp_filter)
