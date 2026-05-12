import cryojax.ndimage as cxim
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from cryojax.jax_util import filter_bmap, NDArrayLike
from cryojax.simulator import BasicImageConfig, ContrastTransferTheory
from cryospax import RelionParticleDataset
from jaxtyping import Array, Float

from hartigan_2dclass.operators import FourierMask

from ._utility_classes import Class2DData


class DatasetPreprocessor(eqx.Module):
    mask_radius_fraction: float
    mask_rolloff_width: float

    def __call__(
        self,
        relion_dataset: RelionParticleDataset,
        indices: NDArrayLike,
        downsample_box_size: int | None,
        *,
        n_images_in_parallel: int,
    ) -> Class2DData:
        image_config = relion_dataset.parameter_file[0]["image_config"]
        relion_stack = relion_dataset[np.asarray(indices).astype(int)]

        images = jnp.asarray(relion_stack["images"])

        if downsample_box_size is not None:
            images, image_config = _downsample_images(
                images,
                image_config,
                target_box_size=downsample_box_size,
                n_images_in_parallel=n_images_in_parallel,
            )
        ctfs = _compute_ctf(
            relion_stack["parameters"]["transfer_theory"],
            image_config,
            n_images_in_parallel,
        )

        coordinate_grid = image_config.get_coordinate_grid(physical=False)
        mask = FourierMask(
            cxim.CircularCosineMask(
                coordinate_grid,
                radius=image_config.shape[0] * self.mask_radius_fraction,
                rolloff_width=self.mask_rolloff_width,
            ).get()
        )

        images_mean = jnp.mean(images, axis=(1, 2), keepdims=True)
        images_std = jnp.std(images, axis=(1, 2), keepdims=True, ddof=1)
        scale = jnp.where(images_std > 1e-4, 1.0 / images_std, 0.0)
        images = (images - images_mean) * scale

        return Class2DData(
            images_fft=cxim.fftn(images, axes=(-2, -1)),
            ctfs=ctfs,
            image_config=image_config,
            mask=mask,
        )


@eqx.filter_vmap(in_axes=(0, None))
def _downsample_image(
    image: Float[Array, "y_dim x_dim"],
    ds_shape: tuple[int, int],
):
    image_ds = cxim.fourier_crop_to_shape(
        image, shape=ds_shape, preserve_mean=True, outputs_real_space=True
    )
    return image_ds


def _downsample_images(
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
        lambda x: _downsample_image(x, new_shape),
        xs=images,
        batch_size=n_images_in_parallel,
    ), ds_image_config


@eqx.filter_vmap(in_axes=(eqx.if_array(0), None))
def _compute_ctf_batch(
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
def _compute_ctf(
    transfer_theory: ContrastTransferTheory,
    image_config: BasicImageConfig,
    n_images_in_parallel: int,
) -> Float[Array, "n_images y_dim x_dim"]:
    return filter_bmap(
        lambda x: _compute_ctf_batch(x, image_config),
        xs=transfer_theory,
        batch_size=n_images_in_parallel,
    )
