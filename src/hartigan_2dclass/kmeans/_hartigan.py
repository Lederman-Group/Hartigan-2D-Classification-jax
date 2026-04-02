import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from ._common_functions import (
    assign_clusters,
    compute_centers,
    compute_loss,
    KMeansSolution,
)


class _HartiganCarry(eqx.Module):
    centers: Float[Array, "K d"]
    cluster_sizes: Int[Array, " K"]
    old_labels: Int[Array, " n"]
    labels: Int[Array, " n"]
    loss: Float[Array, ""]
    counter: Int[Array, ""]


def _remove_point_from_center(center, data_point, cluster_population):
    return center + (center - data_point) / (cluster_population - 1)
    # return (center * cluster_population - data_point) / (cluster_population - 1.0)


def _add_point_to_center(center, data_point, cluster_population):
    return center - (center - data_point) / (cluster_population + 1)
    # return (center * cluster_population + data_point) / (cluster_population + 1.0)


def _locally_update_centers(centers, cluster_sizes, old_label, new_label, data_point):
    centers = centers.at[old_label].set(
        _remove_point_from_center(
            centers[old_label],
            data_point,
            cluster_sizes[old_label],
        )
    )
    centers = centers.at[new_label].set(
        _add_point_to_center(
            centers[new_label],
            data_point,
            cluster_sizes[new_label],
        )
    )
    return centers


@eqx.filter_vmap(in_axes=(None, 0, 0, 0))
def weight_distance(label, cluster_id, cluster_size, distance):
    return jax.lax.cond(
        label == cluster_id,
        lambda x: jax.lax.cond(
            cluster_size <= 1,
            lambda y: -1.0,
            lambda y: y * cluster_size / (cluster_size - 1.0),
            x,
        ),
        lambda x: x * cluster_size / (cluster_size + 1.0),
        distance,
    )


def hartigan_update_label(centers, cluster_sizes, label_point, data_point):
    distances = jnp.sum((data_point[None, ...] - centers) ** 2, axis=-1)
    distances = weight_distance(
        label_point, jnp.arange(centers.shape[0]), cluster_sizes, distances
    )
    return jnp.argmin(distances)


def hartigan_update_labels(labels, cluster_sizes, centers, data):
    def body_fun(i, val):
        labels, centers, cluster_sizes = val

        old_label = labels[i]
        new_label = hartigan_update_label(centers, cluster_sizes, labels[i], data[i])
        labels = labels.at[i].set(new_label)

        pred = jnp.not_equal(old_label, new_label)
        centers = jax.lax.cond(
            pred,
            lambda x: _locally_update_centers(
                x,
                cluster_sizes,
                old_label,
                new_label,
                data[i],
            ),
            lambda x: x,
            centers,
        )

        cluster_sizes = cluster_sizes.at[old_label].add(-1)
        cluster_sizes = cluster_sizes.at[new_label].add(1)

        return (labels, centers, cluster_sizes)

    return jax.lax.fori_loop(0, data.shape[0], body_fun, (labels, centers, cluster_sizes))


def _hartigan_kmeans_step(
    carry: _HartiganCarry,
    data: Float[Array, "n d"],
) -> _HartiganCarry:
    labels, centers, cluster_sizes = hartigan_update_labels(
        carry.labels.copy(), carry.cluster_sizes, carry.centers, data
    )
    loss = compute_loss(data, centers, labels)

    return _HartiganCarry(
        centers=centers,
        cluster_sizes=cluster_sizes,
        labels=labels,
        old_labels=carry.labels,
        loss=loss,
        counter=carry.counter + 1,
    )


# @eqx.filter_jit
def _hart_kmeans_stop_condition(
    carry: _HartiganCarry,
    max_iters: Int[Array, " "],
) -> Bool[Array, ""]:
    cond1 = jnp.logical_not(jnp.array_equal(carry.labels, carry.old_labels))
    cond2 = jnp.greater_equal(max_iters, carry.counter)

    return cond1 & cond2


@eqx.filter_jit
def run_hartigan_kmeans(
    data: Float[Array, "n d"],
    init_centers: Float[Array, "K d"],
    max_iters: Int[Array, ""] = jnp.asarray(1000),
) -> KMeansSolution:
    init_labels = assign_clusters(init_centers, data)
    cluster_sizes = jnp.bincount(init_labels, length=init_centers.shape[0])
    init_centers = compute_centers(data, init_labels, init_centers.shape[0])

    # makes sure the initial label does not trigger the stop condition
    carry = _HartiganCarry(
        centers=init_centers,
        cluster_sizes=cluster_sizes,
        labels=init_labels,
        old_labels=init_labels - 1,
        loss=jnp.asarray(0.0),
        counter=jnp.asarray(0),
    )

    def run_hartigan_inner(carry: _HartiganCarry):
        return jax.lax.while_loop(
            cond_fun=lambda x: _hart_kmeans_stop_condition(x, max_iters=max_iters),
            body_fun=lambda c: _hartigan_kmeans_step(c, data),
            init_val=carry,
        )

    carry = run_hartigan_inner(carry)
    return KMeansSolution(
        centers=carry.centers,
        labels=carry.labels,
        loss=carry.loss,
        n_iterations=carry.counter,
    )
