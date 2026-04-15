# Utils
import equinox as eqx
from cryojax.jax_util import filter_bmap

from hartigan_2dclass.operators import RotateFFT


def _compute_mv(angle, vector, frequency_grid):
    rotation_op = RotateFFT(angle, frequency_grid, dtype=vector.dtype)
    return rotation_op.mv(vector)


def _compute_adj_mv(angle, vector, frequency_grid):
    rotation_op = RotateFFT(angle, frequency_grid, dtype=vector.dtype)
    return rotation_op.adj_mv(vector)


def _compute_adj_mv_batch(angles, vectors, frequency_grid, batch_size):
    @eqx.filter_vmap(in_axes=0)
    def body_fn(x):
        return _compute_adj_mv(x[0], x[1], frequency_grid)

    return filter_bmap(
        lambda x: body_fn(x),
        (angles, vectors),
        batch_size=batch_size,
    )


def _compute_mv_batch(angles, vectors, frequency_grid, batch_size):
    @eqx.filter_vmap(in_axes=0)
    def body_fn(x):
        return _compute_mv(x[0], x[1], frequency_grid)

    return filter_bmap(
        lambda x: body_fn(x),
        (angles, vectors),
        batch_size=batch_size,
    )
