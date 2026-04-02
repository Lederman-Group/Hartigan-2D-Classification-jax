import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from ._common_functions import (
    assign_clusters,
    compute_centers_in_place,
    compute_loss,
    KMeansSolution,
)


class _LloydCarry(eqx.Module):
    centers: Float[Array, "K d"]
    old_labels: Int[Array, " n"]
    labels: Int[Array, " n"]
    loss: Float[Array, ""]
    counter: Int[Array, ""]


def _kmeans_step(
    carry: _LloydCarry,
    data: Float[Array, "n d"],
) -> _LloydCarry:
    labels = assign_clusters(carry.centers, data)
    centers = compute_centers_in_place(carry.centers, data, labels)
    loss = compute_loss(data, centers, labels)
    return _LloydCarry(
        centers=centers,
        old_labels=carry.labels,
        labels=labels,
        loss=loss,
        counter=carry.counter + 1,
    )


def _kmeans_stop_condition(
    carry: _LloydCarry,
    max_iters: Int[Array, " "],
) -> Bool[Array, ""]:
    cond1 = jnp.logical_not(jnp.array_equal(carry.labels, carry.old_labels))
    cond2 = jnp.greater_equal(max_iters, carry.counter)

    return cond1 & cond2


@eqx.filter_jit
def run_lloyd_kmeans(
    data: Float[Array, "n d"],
    init_centers: Float[Array, "K d"],
    max_iters: Int[Array, " "] = jnp.asarray(1000),
) -> KMeansSolution:
    """
    Run Lloyd's k-means clustering algorithm from a given initial set of cluster centers.

    **Arguments:**
        data: The data to cluster, shape (n, d).
        init_centers: The initial centers, shape (K, d).
        max_iters: The maximum number of iterations to run the algorithm.
    **Returns:**
        centers: The final centers, shape (K, d).
        labels: The cluster labels for each data point, shape (n,).
        loss: The loss function value at each iteration.
        counter: The number of iterations performed.
    """

    # init
    init_labels = assign_clusters(init_centers, data)
    init_centers = compute_centers_in_place(init_centers, data, init_labels)

    # makes sure the initial label does not trigger the stop condition
    carry = _LloydCarry(
        centers=init_centers,
        labels=init_labels,
        old_labels=init_labels - 1,
        loss=jnp.asarray(0.0),
        counter=jnp.asarray(0),
    )

    def run_lloyd_kmeans_inner(carry: _LloydCarry):
        return jax.lax.while_loop(
            cond_fun=lambda x: _kmeans_stop_condition(x, max_iters),
            body_fun=lambda c: _kmeans_step(c, data),
            init_val=carry,
        )

    carry = run_lloyd_kmeans_inner(carry)

    return KMeansSolution(
        centers=carry.centers,
        labels=carry.labels,
        loss=carry.loss,
        n_iterations=carry.counter,
    )
