import jax
import jax.numpy as jnp
from jaxtyping import Array, Inexact, PyTree


def pytree_to_fp32(x: PyTree) -> PyTree:
    """Downcast all float64/complex128 leaves of a pytree to float32/complex64.

    Used to run a heavy computation in single precision inside a
    ``with jax.enable_x64(False)`` block while the rest of the library runs in
    double precision. Leaves of other dtypes are left untouched.
    """

    def _promote(leaf):
        if isinstance(leaf, (Array, jax.ShapeDtypeStruct)):
            if leaf.dtype == jnp.float64:
                return leaf.astype(jnp.float32)
            elif leaf.dtype == jnp.complex128:
                return leaf.astype(jnp.complex64)
        return leaf

    return jax.tree.map(_promote, x)


def safe_divide(
    numerator: Inexact[Array, " ..."],
    denominator: Inexact[Array, " ..."],
    *,
    rtol: float | None = None,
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

    ``rtol`` defaults to ``sqrt(machine-epsilon)`` of ``denominator``'s dtype, so
    the floor tracks the working precision: ~3e-4 in single precision (where a
    tiny ``lhs`` would amplify float32 noise) and ~1e-8 in double (where much
    smaller values can be trusted). Pass ``rtol`` explicitly to override.
    """
    if rtol is None:
        rtol = float(jnp.finfo(denominator.dtype).eps) ** 0.5
    floor = rtol * jnp.max(jnp.abs(denominator))
    inv_denominator = jnp.where(jnp.abs(denominator) <= floor, 0.0, 1.0 / denominator)
    return numerator * inv_denominator
