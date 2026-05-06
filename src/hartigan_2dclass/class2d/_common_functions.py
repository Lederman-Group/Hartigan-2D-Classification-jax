import cryojax.ndimage as cxim
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig, ContrastTransferTheory
from cryospax import RelionParticleDataset
from jaxtyping import Array, Complex, Float, Int
from tqdm import tqdm

from hartigan_2dclass.grid_search import FourierSpaceHierarchicaSE3CorrSearch
from hartigan_2dclass.operators import FourierMask

from ._assignments import LloydClassAssignment
from ._averaging import Class2DAverage, Class2DAveraging


######### Downsampling functions #########
@eqx.filter_vmap(in_axes=(0, None))
def downsample_image(
    image: Float[Array, "y_dim x_dim"],
    ds_shape: tuple[int, int],
):
    image_ds = cxim.fourier_crop_to_shape(image, shape=ds_shape, preserve_mean=True)
    return image_ds


def downsample_images(
    images: Float[Array, "n_images y_dim x_dim"],
    image_config: BasicImageConfig,
    target_box_size: int,
    *,
    n_images_in_parallel: int,
):
    new_shape = (target_box_size, target_box_size)

    downsample_factor = image_config.shape[0] / target_box_size
    ds_pixel_size = image_config.pixel_size * downsample_factor
    ds_image_config = BasicImageConfig(
        shape=new_shape,
        pixel_size=ds_pixel_size,
        voltage_in_kilovolts=image_config.voltage_in_kilovolts,
        precompute_mode="all",
    )

    return filter_bmap(
        lambda x: downsample_image(x, new_shape),
        xs=images,
        batch_size=n_images_in_parallel,
    ), ds_image_config


######### Angle and shift search functions #########
@eqx.filter_vmap(in_axes=(None, None, 0, None, None, None))
def _search_angles_and_shifts(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    class_avg: Complex[Array, "y_dim x_dim"],
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
    n_angles_in_parallel: int,
    n_shifts_in_parallel: int,
) -> tuple[Float[Array, " n_classes"], Float[Array, "n_classes 2"]]:
    angles, shifts = se3_grid_search.search(
        image_fft,
        class_avg,
        filter=ctf,
        n_angles_in_parallel=n_angles_in_parallel,
        n_shifts_in_parallel=n_shifts_in_parallel,
    )
    return angles, shifts


@eqx.filter_vmap(in_axes=(0, 0, None, None, None, None, None))
def _search_angles_and_shifts_all_classes(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    class_avgs: Complex[Array, "n_classes y_dim x_dim"],
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
    n_shifts_in_parallel: int,
) -> tuple[Float[Array, "n_classes n_classes"], Float[Array, "n_classes n_classes 2"]]:
    return filter_bmap(
        lambda x: _search_angles_and_shifts(
            image_fft, ctf, x, se3_grid_search, n_angles_in_parallel, n_shifts_in_parallel
        ),
        xs=class_avgs,
        batch_size=n_classes_in_parallel,
    )


@eqx.filter_jit
def search_angles_and_shifts_all_images(
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    class_averages_as_array: Complex[Array, "n_classes y_dim x_dim"],
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
    n_images_in_parallel: int,
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
    n_shifts_in_parallel: int,
) -> tuple[Float[Array, "n_images n_classes"], Float[Array, "n_images n_classes 2"]]:
    return filter_bmap(
        lambda x: _search_angles_and_shifts_all_classes(
            x[0],
            x[1],
            class_averages_as_array,
            se3_grid_search,
            n_classes_in_parallel,
            n_angles_in_parallel,
            n_shifts_in_parallel,
        ),
        xs=(images_fft, ctfs),
        batch_size=n_images_in_parallel,
    )


############### Computing the CTF ########################################################
@eqx.filter_vmap(in_axes=(eqx.if_array(0), None))
def compute_ctf_batch(
    transfer_theory: ContrastTransferTheory, image_config: BasicImageConfig
) -> Float[Array, "y_dim x_dim"]:
    frequency_grid = image_config.get_frequency_grid(physical=True, full=True)

    return transfer_theory.ctf(
        frequency_grid,
        wavelength_in_angstroms=image_config.wavelength_in_angstroms,
        phase_shift=transfer_theory.phase_shift,
        amplitude_contrast_ratio=transfer_theory.amplitude_contrast_ratio,
        outputs_exp=False,
    )


@eqx.filter_jit
def compute_ctf(
    transfer_theory: ContrastTransferTheory,
    image_config: BasicImageConfig,
    n_images_in_parallel: int,
) -> Float[Array, "n_images y_dim x_dim"]:
    return filter_bmap(
        lambda x: compute_ctf_batch(x, image_config),
        xs=transfer_theory,
        batch_size=n_images_in_parallel,
    )


@eqx.filter_vmap(in_axes=(0, None, None, None, None))
def compute_class_averages(
    class_averages_as_object: Class2DAverage,
    mask_operator: FourierMask,
    image_config: BasicImageConfig,
    centers_image: bool,
    filter,
):
    return class_averages_as_object.get(
        mask_operator, image_config, centers_image, filter
    )


############### Computing class averages with all images ################################
def compute_final_classes(
    relion_dataset: RelionParticleDataset,
    class_averages_as_array: Complex[Array, "n_classes y_dim x_dim"],
    lloyd_assigner: LloydClassAssignment,
    class2d_averaging: Class2DAveraging,
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch,
    mask_operator: FourierMask,
    ds_box_size: int | None,
    *,
    n_images_in_parallel: int,
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
    n_shifts_in_parallel: int,
) -> tuple[
    Float[Array, "n_classes y_dim x_dim"],
    Int[Array, " n_images"],
    Float[Array, "n_images n_classes"],
    Float[Array, "n_images n_classes 2"],
]:
    n_images = len(relion_dataset)
    angles = np.zeros((n_images, class_averages_as_array.shape[0]))
    shifts = np.zeros((n_images, class_averages_as_array.shape[0], 2))
    assignments = np.zeros((n_images,), dtype=np.int32)
    batch_size = 5000
    image_config = relion_dataset.parameter_file[0]["image_config"]

    class_averages_lhs = jnp.zeros_like(class_averages_as_array)
    class_averages_rhs = jnp.zeros_like(class_averages_as_array)

    for i in tqdm(
        range(0, n_images, batch_size),
        desc="Computing final class averages",
        unit="batch",
    ):
        batch_indices = np.arange(i, min(i + batch_size, n_images))
        relion_stack = relion_dataset[batch_indices]
        if ds_box_size is not None:
            images, image_config = downsample_images(
                images=jnp.asarray(relion_stack["images"]),
                image_config=image_config,
                target_box_size=ds_box_size,
                n_images_in_parallel=n_angles_in_parallel,
            )
            images_fft = cxim.fftn(images, axes=(-2, -1))
        else:
            images_fft = cxim.fftn(relion_stack["images"], axes=(-2, -1))

        ctfs = compute_ctf(
            relion_stack["parameters"]["transfer_theory"],
            image_config,
            n_images_in_parallel=n_images_in_parallel,
        )

        angles_batch, shifts_batch = search_angles_and_shifts_all_images(
            images_fft=images_fft,
            ctfs=ctfs,
            class_averages_as_array=class_averages_as_array,
            se3_grid_search=se3_grid_search,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            n_angles_in_parallel=n_angles_in_parallel,
            n_shifts_in_parallel=n_shifts_in_parallel,
        )

        assignments_batch = lloyd_assigner(
            images=images_fft,
            ctfs=ctfs,
            angles=angles_batch,
            shifts=shifts_batch,
            class_averages_as_array=class_averages_as_array,
            key=None,
            uncertainty=0.0,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
        )
        class_avgs_batch = class2d_averaging(
            images_fft=images_fft,
            ctfs=ctfs,
            angles=angles_batch,
            shifts=shifts_batch,
            assignments=assignments_batch,
            n_images_in_parallel=n_images_in_parallel,
        )

        class_averages_lhs += class_avgs_batch.lhs
        class_averages_rhs += class_avgs_batch.rhs

        angles[batch_indices] = angles_batch
        shifts[batch_indices] = shifts_batch
        assignments[batch_indices] = assignments_batch

    class_averages = Class2DAverage(lhs=class_averages_lhs, rhs=class_averages_rhs)

    class_averages_fft = compute_class_averages(
        class_averages, mask_operator, image_config, True, None
    )

    class_averages_real = cxim.ifftn(class_averages_fft, axes=(-2, -1)).real
    assignments = jnp.asarray(assignments)
    angles = jnp.asarray(angles)
    shifts = jnp.asarray(shifts)

    return class_averages_real, assignments, angles, shifts
