import jax.numpy as jnp
import numpy as np
from cryospax import RelionParticleDataset
from jaxtyping import Array, Float
from tqdm import tqdm

from ._averaging import Class2DAverage
from ._toolbox import Class2DToolbox
from ._utility_classes import Class2DCarry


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

    angles = np.zeros((n_images, n_classes))
    shifts = np.zeros((n_images, n_classes, 2))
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
            angles=jnp.zeros((subset_size, n_classes)),
            shifts=jnp.zeros((subset_size, n_classes, 2)),
            assignments=jnp.ones((subset_size,), dtype=np.int32) * -1,
            class_averages=Class2DAverage(
                lhs=carry["class_averages"].lhs,
                rhs=carry["class_averages"].rhs,
            ),
        )
        carry_batch = toolbox.search_angles_and_shifts(
            data=data,
            carry=carry_batch,
        )
        carry_batch = toolbox.assign(
            data=data,
            carry=carry_batch,
            method="lloyd",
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
        angles=jnp.asarray(angles),
        shifts=jnp.asarray(shifts),
        assignments=jnp.asarray(assignments),
    )
