import jax.numpy as jnp
import numpy as np
from cryospax import RelionParticleDataset
from jaxtyping import Array, Float
from tqdm import tqdm

from hartigan_2dclass.core import Class2DAverage, Class2DCarry

from .._2dclass_util import Class2DToolbox


############### Computing class averages with all images ################################
def compute_final_classes(
    relion_dataset: RelionParticleDataset,
    carry: Class2DCarry,
    toolbox: Class2DToolbox,
    downsample_box_size: int | None = None,
    whitening_filter: Float[Array, "y_dim x_dim"] | None = None,
) -> Class2DCarry:
    n_images = len(relion_dataset)
    n_classes = toolbox.n_classes

    angles = np.zeros((n_images,))
    shifts = np.zeros((n_images, 2))
    assignments = np.zeros((n_images,), dtype=np.int32)
    batch_size = 5000

    class_averages_lhs = jnp.zeros_like(carry["class_averages"].lhs)
    class_averages_rhs = jnp.zeros_like(carry["class_averages"].rhs)

    for i in tqdm(
        range(0, n_images, batch_size),
        desc="Computing final class averages",
        unit="batch",
    ):
        batch_indices = np.arange(i, min(i + batch_size, n_images))
        data = toolbox.extract_data(
            relion_dataset=relion_dataset,
            indices=batch_indices,
            downsample_box_size=downsample_box_size,
            whitening_filter=whitening_filter,
        )

        subset_size = len(batch_indices)
        carry_batch = Class2DCarry(
            data_indices=jnp.asarray(batch_indices, dtype=jnp.int32),
            angles=jnp.zeros((subset_size, n_classes)),
            shifts=jnp.zeros((subset_size, n_classes, 2)),
            assignments=jnp.ones((subset_size,), dtype=np.int32) * -1,
            class_averages=Class2DAverage(
                lhs=carry["class_averages"].lhs,
                rhs=carry["class_averages"].rhs,
            ),
            class_populations=carry["class_populations"],
        )
        carry_batch = toolbox.assign(
            data=data,
            carry=carry_batch,
            method="b-lloyd",
            key=None,
            uncertainty=0.0,
        )

        carry_batch = toolbox.average(
            data=data,
            carry=carry_batch,
        )

        class_averages_lhs += carry_batch["class_averages"].lhs
        class_averages_rhs += carry_batch["class_averages"].rhs

        angles[batch_indices] = carry_batch["angles"]
        shifts[batch_indices] = carry_batch["shifts"]
        assignments[batch_indices] = carry_batch["assignments"]

    class_averages = Class2DAverage(lhs=class_averages_lhs, rhs=class_averages_rhs)

    return Class2DCarry(
        class_averages=class_averages,
        # Every image of the dataset was visited, in order.
        data_indices=jnp.arange(n_images, dtype=jnp.int32),
        angles=jnp.asarray(angles),
        shifts=jnp.asarray(shifts),
        assignments=jnp.asarray(assignments),
        class_populations=jnp.bincount(assignments, minlength=n_classes),
    )
