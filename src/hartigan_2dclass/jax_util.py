import jax.numpy as jnp
from jaxtyping import Array, Inexact


def safe_divide(
    numerator: Inexact[Array, " ..."],
    denominator: Inexact[Array, " ..."],
    *,
    rtol: float = 1e-4,
) -> Inexact[Array, " ..."]:
    """Divide, zeroing out entries where the denominator is negligible.

    The denominator is treated as zero when its magnitude falls below
    ``rtol * max(|denominator|)`` (a *relative* floor), rather than only when it
    is within an absolute tolerance of zero. This matters for the class-average
    solve ``rhs / lhs``: at Fourier pixels where the accumulated ``CTF**2``
    (``lhs``) is tiny-but-nonzero (e.g. ~1e-7), an absolute threshold lets the
    division blow up into a single huge coefficient — a plane-wave artifact in
    real space. Anchoring the threshold to the peak magnitude suppresses those
    unmeasured frequencies instead.
    """
    floor = rtol * jnp.max(jnp.abs(denominator))
    inv_denominator = jnp.where(jnp.abs(denominator) <= floor, 0.0, 1.0 / denominator)
    return numerator * inv_denominator
