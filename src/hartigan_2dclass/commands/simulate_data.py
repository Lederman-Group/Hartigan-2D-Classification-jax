#!/usr/bin/env python3
import argparse
import datetime
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Union
from typing_extensions import Literal

import jax.numpy as jnp
import yaml
from pydantic import (
    BaseModel,
    Field,
    field_serializer,
    FilePath,
    PositiveFloat,
    PositiveInt,
)

from ._dataset_simulation_utils import (
    simulate_relion_dataset,
)


class DatasetSimulatorConfig(BaseModel, extra="forbid"):
    """
    Parameters for the data generation pipeline.

    If an item can be either a list or a single value, the list will be used as the range for random data generation. For example, if `offset_x_in_angstroms` is defined as `[0, 10]`, the offset in the x direction will be randomly generated between 0 and 10 for each image. If a single value is provided, the same value will be used for all images.

    """  # noqa

    # Experiment setup
    number_of_images: PositiveInt = Field(description="Number of images to generate.")

    data_sign: Literal["dark-on-light", "light-on-dark"] = Field(
        default="dark-on-light",
        description="Sign convention for the data. "
        + "'dark-on-light' means that the particles "
        + "are dark on a light background (default). "
        + "'light-on-dark' means that the particles "
        + "are light on a dark background.",
    )
    # Instrument
    pixel_size: PositiveFloat = Field(description="Pixel size in Angstroms.")
    box_size: PositiveInt = Field(description="Size of the simulation box in pixels.")
    pad_scale: PositiveInt = Field(
        1, description="Factor to scale the box size for padding."
    )
    voltage_in_kilovolts: PositiveFloat = Field(
        300.0, description="Voltage in kilovolts."
    )

    # Pose
    offset_x_box_fraction: Union[float, List[float]] = Field(
        [-0.2, 0.2], description="Offset in x direction as a fraction of the box size."
    )
    offset_y_box_fraction: Union[float, List[float]] = Field(
        [-0.2, 0.2], description="Offset in y direction as a fraction of the box size."
    )
    removes_in_plane_rotation: bool = Field(
        False,
        description="If True, removes the in-plane rotation from the pose.",
    )
    rotation_distribution: Literal["uniform", "non-uniform"] = Field(
        "uniform",
        description="'uniform' samples rotations uniformly over SO(3). 'non-uniform' "
        "samples a mixture: with probability vmf_alpha the viewing direction is "
        "concentrated around vmf_mu (von Mises-Fisher-like, concentration vmf_kappa, "
        "uniform in-plane angle), otherwise the rotation is uniform.",
    )
    vmf_mu: List[float] = Field(
        [0.0, 0.0, 1.0],
        min_length=3,
        max_length=3,
        description="'non-uniform' only. Preferred viewing direction (3-vector, "
        "normalized internally).",
    )
    vmf_kappa: PositiveFloat = Field(
        10.0,
        description="'non-uniform' only. Concentration around vmf_mu; larger is "
        "tighter.",
    )
    vmf_alpha: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="'non-uniform' only. Fraction of images drawn from the "
        "concentrated component; the rest are uniform.",
    )
    applies_noise: bool = Field(
        True,
        description="If True, noise will be added to the simulated images.",
    )
    applies_ctf: bool = Field(
        True,
        description="If True, CTF will be applied to the simulated images.",
    )

    # Transfer Theory
    defocus_in_angstroms: Union[PositiveFloat, List[PositiveFloat]] = Field(
        [6725, 29000], description="Defocus in Angstroms."
    )
    astigmatism_in_angstroms: Union[float, List[float]] = Field(
        [0.0, 1645], description="Astigmatism in Angstroms."
    )
    astigmatism_angle_in_degrees: Union[float, List[float]] = Field(
        [-90.0, 90.0], description="Astigmatism angle in degrees."
    )
    phase_shift: Union[float, List[float]] = Field(
        0.0, description="Phase shift in radians."
    )
    amplitude_contrast_ratio: PositiveFloat = Field(
        0.1, description="Amplitude contrast ratio."
    )
    spherical_aberration_in_mm: PositiveFloat = Field(
        2.7, description="Microscope spherical aberration in mm."
    )
    ctf_scale_factor: PositiveFloat = Field(1.0, description="CTF scale factor.")
    envelope_b_factor: Union[float, List[float]] = Field(
        0.0, description="Envelope B-factor in Angstroms^2."
    )

    # Noise and randomness
    noise_snr: Union[PositiveFloat, List[PositiveFloat]] = Field(
        description="Signal to noise ratio."
    )
    mask_radius: Optional[PositiveFloat] = Field(
        default=None,
        description="Radius for a circular cryojax Mask."
        + " This is used to compute the variance of the signal, "
        + "and then define the noise variance through the SNR. "
        + "If None, will be set to box_size // 3.",
    )
    mask_rolloff_width: PositiveFloat = Field(
        default=1.0, description="Width of the rolloff for the mask. "
    )

    rng_seed: int = Field(0, description="Seed for random number generation.")

    # I/O
    path_to_relion_project: Path = Field(
        description="Path to the RELION project directory."
    )
    path_to_starfile: Path = Field(description="Path to the RELION star file.")
    images_per_file: PositiveInt = Field(description="Images per .mrcs.")
    batch_size_for_generation: PositiveInt = Field(
        default=1,
        description="Batch size for the data generation. "
        + "This is used to generate the data in batches.",
    )
    path_to_volume_parametrization: FilePath = Field(
        description="Path to the either a volume in .mrc format"
        " or an atomic model in .pdb or .cif format"
    )
    overwrite: bool = Field(False, description="Overwrite existing files if True.")

    @field_serializer("offset_x_box_fraction")
    def serialize_offset_x_box_fraction(self, v):
        if isinstance(v, float):
            v = jnp.array([v, v])
        else:
            v = jnp.array(v)
        return v

    @field_serializer("offset_y_box_fraction")
    def serialize_offset_y_box_fraction(self, v):
        if isinstance(v, float):
            v = jnp.array([v, v])
        else:
            v = jnp.array(v)
        return v

    @field_serializer("defocus_in_angstroms")
    def serialize_defocus_in_angstroms(self, v):
        if isinstance(v, float):
            v = jnp.array([v, v])
        else:
            v = jnp.array(v)
        return v

    @field_serializer("astigmatism_in_angstroms")
    def serialize_astigmatism_in_angstroms(self, v):
        if isinstance(v, float):
            v = jnp.array([v, v])
        else:
            v = jnp.array(v)
        return v

    @field_serializer("astigmatism_angle_in_degrees")
    def serialize_astigmatism_angle(self, v):
        if isinstance(v, float):
            v = jnp.array([v, v])
        else:
            v = jnp.array(v)
        return v

    @field_serializer("phase_shift")
    def serialize_phase_shift(self, v):
        if isinstance(v, float):
            v = jnp.array([v, v])
        else:
            v = jnp.array(v)
        return v

    @field_serializer("envelope_b_factor")
    def serialize_envelope_b_factor(self, v):
        if isinstance(v, float):
            v = jnp.array([v, v])
        else:
            v = jnp.array(v)
        return v

    @field_serializer("noise_snr")
    def serialize_noise_snr(self, v):
        if isinstance(v, float):
            v = jnp.array([v, v])
        else:
            v = jnp.array(v)
        return v

    @field_serializer("mask_radius")
    def serialize_noise_radius_mask(self, v):
        if v is None:
            v = self.box_size // 3

        elif v > self.box_size:
            warnings.warn(
                "Noise radius mask is greater than box size. Setting to box size."
            )
            v = self.box_size

        return v


def add_args(parser):
    parser.add_argument(
        "--config", type=str, default=None, help="Path to the config (yaml) file"
    )
    return parser


def mkbasedir(out):
    if not os.path.exists(out):
        try:
            os.makedirs(out)
        except (FileExistsError, PermissionError):
            raise ValueError("Output path does not exist and cannot be created.")
    return


def warnexists(out):
    if os.path.exists(out):
        Warning("Warning: {} already exists. Overwriting.".format(out))


def main(args):
    with open(args.config, "r") as f:
        config_dict = yaml.safe_load(f)
        config = dict(DatasetSimulatorConfig(**config_dict).model_dump())

    project_path = config["path_to_relion_project"]
    warnexists(project_path)
    mkbasedir(project_path)
    print(
        "A copy of the config file and the log will be written to {}".format(project_path)
    )
    sys.stdout.flush()

    # make copy of config to output_path

    logger = logging.getLogger()
    logger_fname = datetime.datetime.now().strftime("%Y-%m-%d-%H")
    logger_fname = os.path.join(project_path, logger_fname + ".log")
    fhandler = logging.FileHandler(filename=logger_fname, mode="a")
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    fhandler.setFormatter(formatter)
    logger.addHandler(fhandler)
    logger.setLevel(logging.INFO)

    config_fname = os.path.basename(args.config)
    os.system("cp {} {}".format(args.config, os.path.join(project_path, config_fname)))

    logging.info(
        "A copy of the used config file has been written to {}".format(
            os.path.join(project_path, config_fname)
        )
    )

    logging.info("Simulating particle stack...")
    simulate_relion_dataset(config)
    logging.info("Simulation complete.")
    logging.info("Output written to {}".format(project_path))

    return


def main_cli():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=yaml.dump(DatasetSimulatorConfig.model_json_schema(), indent=4),
    )
    main(add_args(parser).parse_args())


if __name__ == "__main__":
    main_cli()
