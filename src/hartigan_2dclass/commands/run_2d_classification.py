#!/usr/bin/env python3
"""
Run 2D classification on a RELION particle dataset using Lloyd, Hartigan,
and/or mini-batch Hartigan k-means.  Each algorithm is controlled by a boolean
flag in the config; results are saved and metrics logged immediately after each
algorithm finishes.

Output layout::

    output_dir/
    ├── lloyd/                        # present only when runs_lloyd: true
    │   ├── class_averages.npy        # (n_classes, H, W), real-space
    │   ├── assignments.npy           # (n_images,), int
    │   ├── angles.npy                # (n_images, n_classes), float
    │   ├── shifts.npy                # (n_images, n_classes, 2), float
    │   ├── populations.npy           # (n_classes,), int
    │   └── recon_errors.npy          # (n_images,), float
    ├── hartigan/                     # present only when runs_hartigan: true
    │   └── ...
    ├── mb_hartigan/                  # present only when runs_mb_hartigan: true
    │   └── ...
    ├── <config_basename>.yaml
    └── YYYY-MM-DD-HH.log
"""

import argparse
import datetime
import logging
import shutil
import sys
from pathlib import Path
from typing import Optional

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import yaml
from cryospax import RelionParticleDataset, RelionParticleParameterFile
from pydantic import BaseModel, Field, PositiveInt

from hartigan_2dclass.class2d import (
    Class2DToolbox,
    Hartigan2DClass,
    Lloyd2DClass,
    MBHartigan2DClass,
)
from hartigan_2dclass.class2d._base_classes import Class2DSolution
from hartigan_2dclass.metrics import (
    adjusted_rand_index,
    mean_pairwise_ncc,
    n_sparse_classes,
    normalized_mutual_info,
    population_entropy,
)


# ---------------------------------------------------------------------------
# Configuration schema
# ---------------------------------------------------------------------------


class SE3GridSearchConfig(BaseModel):
    """Parameters for the SE3 hierarchical pose search."""

    base_res: PositiveInt = Field(1, description="Base resolution for the angle grid.")
    n_candidates: PositiveInt = Field(
        6, description="Number of candidate poses kept at each refinement round."
    )
    n_rounds: PositiveInt = Field(
        4, description="Number of hierarchical refinement rounds."
    )
    shift_search_width_fraction: float = Field(
        1 / 3, description="Shift search area as a fraction of the box size."
    )


class ComputeConfig(BaseModel):
    """Parallelism settings."""

    n_images_in_parallel: PositiveInt = Field(
        100, description="Images processed in parallel."
    )
    n_classes_in_parallel: PositiveInt = Field(
        1, description="Classes processed in parallel during pose search."
    )
    n_angles_in_parallel: PositiveInt = Field(
        1, description="Angles processed in parallel during pose search."
    )
    n_shifts_in_parallel: PositiveInt = Field(
        1, description="Shifts processed in parallel during pose search."
    )


class MaskConfig(BaseModel):
    """Circular cosine mask parameters."""

    radius_fraction: float = Field(
        0.5, description="Mask radius as a fraction of the box size."
    )
    rolloff_width: float = Field(
        1.0, description="Rolloff width (in pixels) for the cosine mask taper."
    )


class Class2DConfig(BaseModel, extra="forbid"):
    """Parameters for running 2D classification."""

    # --- Data ---
    path_to_dataset: Path = Field(
        description="Path to the RELION project directory that contains the star file."
    )
    starfile_name: str = Field(
        "particles.star",
        description="Name of the RELION star file inside path_to_dataset.",
    )
    downsample_box_size: Optional[PositiveInt] = Field(
        None,
        description="Downsample box size in pixels. None keeps the original box size.",
    )
    estimates_shifts: bool = Field(
        True, description="Whether to estimate in-plane shifts during classification."
    )

    # --- Which algorithms to run ---
    runs_lloyd: bool = Field(True, description="Run Lloyd 2D classification.")
    runs_hartigan: bool = Field(True, description="Run Hartigan 2D classification.")
    runs_mb_hartigan: bool = Field(
        False, description="Run mini-batch Hartigan 2D classification."
    )

    # --- Classification ---
    n_classes: PositiveInt = Field(50, description="Number of 2D classes.")
    max_iters: PositiveInt = Field(20, description="Maximum number of iterations.")
    batch_size_per_class: PositiveInt = Field(
        100, description="Particles per class used to build the working subset."
    )
    rng_seed: int = Field(42, description="Random seed for reproducibility.")

    # --- Sub-configs ---
    se3_grid_search: SE3GridSearchConfig = Field(default_factory=SE3GridSearchConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    mask: MaskConfig = Field(default_factory=MaskConfig)

    # --- Output ---
    output_dir: Path = Field(description="Directory to write all outputs into.")
    overwrite: bool = Field(
        False, description="Allow overwriting an existing output_dir."
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mkbasedir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _collect_overrides(args: argparse.Namespace, *fields: str) -> dict:
    """Return {field: value} for every field that was explicitly set on the CLI."""
    return {f: getattr(args, f) for f in fields if getattr(args, f) is not None}


def _setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("run_2d_classification")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh = logging.FileHandler(log_path, mode="a")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def _log_and_save(
    solution: Class2DSolution,
    out_dir: Path,
    label: str,
    # all_data: Class2DData,
    n_images_in_parallel: int,
    n_classes: int,
    logger: logging.Logger,
) -> None:
    """Compute per-algorithm metrics, log them, and save all arrays."""
    centroids_np = np.array(solution.class_averages)
    assignments_np = np.array(solution.assignments)
    angles_np = np.array(solution.angles)
    shifts_np = np.array(solution.shifts)

    populations = np.array(jnp.bincount(solution.assignments, minlength=n_classes))
    logger.info("%s  populations: %s", label, populations.tolist())

    entropy = population_entropy(populations)
    n_sparse = n_sparse_classes(populations)
    ncc = mean_pairwise_ncc(centroids_np)

    logger.info("%s  population entropy:       %.6f nats", label, entropy)
    logger.info("%s  sparse classes (<1%%):    %d / %d", label, n_sparse, n_classes)
    logger.info("%s  mean pairwise class NCC:  %.6f", label, ncc)

    # centroids_fft = cxim.fftn(jnp.array(centroids_np), axes=(-2, -1))
    # recon_errors = np.array(
    #     compute_recon_errors(
    #         all_data.images_fft,
    #         all_data.ctfs,
    #         centroids_fft,
    #         solution.assignments,
    #         solution.angles,
    #         solution.shifts,
    #         all_data.mask,
    #         all_data.image_config,
    #         n_images_in_parallel,
    #     )
    # )
    # logger.info("%s  mean reconstruction error: %.6e", label, recon_errors.mean())

    np.save(out_dir / "class_averages.npy", centroids_np)
    np.save(out_dir / "assignments.npy", assignments_np)
    np.save(out_dir / "angles.npy", angles_np)
    np.save(out_dir / "shifts.npy", shifts_np)
    np.save(out_dir / "populations.npy", populations)
    # np.save(out_dir / "recon_errors.npy", recon_errors)
    logger.info("%s  results written to %s", label, out_dir)


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------


def add_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to a YAML config file (see --help epilog for schema).",
    )

    # --- Optional overrides (take precedence over the YAML config) ---
    g = parser.add_argument_group("config overrides")
    g.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="Override output_dir.",
    )
    g.add_argument(
        "--downsample_box_size",
        type=int,
        default=None,
        metavar="N",
        help="Override downsample_box_size.",
    )
    g.add_argument(
        "--n_classes", type=int, default=None, metavar="N", help="Override n_classes."
    )
    g.add_argument(
        "--max_iters", type=int, default=None, metavar="N", help="Override max_iters."
    )
    g.add_argument(
        "--batch_size_per_class",
        type=int,
        default=None,
        metavar="N",
        help="Override batch_size_per_class.",
    )
    g.add_argument(
        "--rng_seed", type=int, default=None, metavar="N", help="Override rng_seed."
    )
    g.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override overwrite.",
    )
    g.add_argument(
        "--runs_lloyd",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override runs_lloyd.",
    )
    g.add_argument(
        "--runs_hartigan",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override runs_hartigan.",
    )
    g.add_argument(
        "--runs_mb_hartigan",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override runs_mb_hartigan.",
    )

    # compute sub-config
    g.add_argument(
        "--n_images_in_parallel",
        type=int,
        default=None,
        metavar="N",
        help="Override compute.n_images_in_parallel.",
    )
    g.add_argument(
        "--n_classes_in_parallel",
        type=int,
        default=None,
        metavar="N",
        help="Override compute.n_classes_in_parallel.",
    )
    g.add_argument(
        "--n_angles_in_parallel",
        type=int,
        default=None,
        metavar="N",
        help="Override compute.n_angles_in_parallel.",
    )
    g.add_argument(
        "--n_shifts_in_parallel",
        type=int,
        default=None,
        metavar="N",
        help="Override compute.n_shifts_in_parallel.",
    )

    return parser


def main(args) -> None:
    with open(args.config, "r") as f:
        config = Class2DConfig(**yaml.safe_load(f))

    # Apply CLI overrides on top of the YAML config.
    overrides = _collect_overrides(
        args,
        "output_dir",
        "downsample_box_size",
        "n_classes",
        "max_iters",
        "batch_size_per_class",
        "rng_seed",
        "n_whitening_images",
        "overwrite",
        "runs_lloyd",
        "runs_hartigan",
        "runs_mb_hartigan",
    )
    compute_overrides = _collect_overrides(
        args,
        "n_images_in_parallel",
        "n_classes_in_parallel",
        "n_angles_in_parallel",
        "n_shifts_in_parallel",
    )
    if compute_overrides:
        overrides["compute"] = config.compute.model_copy(update=compute_overrides)
    if overrides:
        config = config.model_copy(update=overrides)

    if not (config.runs_lloyd or config.runs_hartigan or config.runs_mb_hartigan):
        raise ValueError(
            "At least one of runs_lloyd, runs_hartigan, runs_mb_hartigan must be true."
        )

    output_dir = config.output_dir
    if output_dir.exists() and not config.overwrite:
        raise FileExistsError(
            f"Output directory '{output_dir}' already exists. "
            "Set overwrite: true in the config to allow overwriting."
        )
    _mkbasedir(output_dir)

    log_name = datetime.datetime.now().strftime("%Y-%m-%d-%H") + ".log"
    logger = _setup_logger(output_dir / log_name)

    shutil.copy(args.config, output_dir / Path(args.config).name)
    logger.info("Config copied to %s", output_dir / Path(args.config).name)

    # --- Load dataset ---
    star_path = config.path_to_dataset / config.starfile_name
    logger.info("Loading dataset from %s", star_path)
    parameter_file = RelionParticleParameterFile(
        str(star_path),
        options={"broadcasts_image_config": False},
    )
    relion_dataset = RelionParticleDataset(
        parameter_file,
        path_to_relion_project=str(config.path_to_dataset),
    )
    n_images = len(relion_dataset)
    logger.info("Dataset contains %d images.", n_images)

    # --- Build toolboxes ---
    _se3_opts = config.se3_grid_search.model_dump()
    _compute_opts = config.compute.model_dump()
    _mask_opts = config.mask.model_dump()
    # Hartigan uses nearest-neighbor rotation (order=0); Lloyd uses bilinear (default).
    toolbox_lloyd = Class2DToolbox(
        n_classes=config.n_classes,
        se3_grid_search_options=_se3_opts,
        compute_options=_compute_opts,
        mask_options=_mask_opts,
    )
    toolbox_hartigan = Class2DToolbox(
        n_classes=config.n_classes,
        se3_grid_search_options=_se3_opts,
        compute_options=_compute_opts,
        mask_options=_mask_opts,
        rotation_options={"order": 0},
    )

    # --- Whitening filter ---
    whitening_filter = toolbox_lloyd.compute_whitening_filter(
        relion_dataset,
        downsample_box_size=config.downsample_box_size,
        n_images_in_parallel=2000,
    )

    # --- Extract all images for metric computation ---
    # logger.info("Extracting all %d images for metric computation ...", n_images)
    # all_data, _ = toolbox_lloyd.extract_data(
    #     relion_dataset,
    #     indices=np.arange(n_images),
    #     downsample_box_size=config.downsample_box_size,
    #     whitening_filter=whitening_filter,
    # )
    # logger.info(
    #     "Loaded %d images, box size %dx%d",
    #     all_data.images_fft.shape[0],
    #     all_data.images_fft.shape[1],
    #     all_data.images_fft.shape[2],
    # )

    key = jr.key(config.rng_seed)
    solutions: dict[str, Class2DSolution] = {}

    # --- Lloyd ---
    if config.runs_lloyd:
        lloyd_dir = output_dir / "lloyd"
        _mkbasedir(lloyd_dir)
        logger.info(
            "Running Lloyd 2D classification (n_classes=%d, max_iters=%d) ...",
            config.n_classes,
            config.max_iters,
        )
        solution = Lloyd2DClass(
            max_iters=config.max_iters,
            batch_size_per_class=config.batch_size_per_class,
            toolbox=toolbox_lloyd,
        ).fit(
            key,
            relion_dataset=relion_dataset,
            downsample_box_size=config.downsample_box_size,
            whitening_filter=whitening_filter,
            diagnostic_output_dir=str(lloyd_dir / "diagnostic"),
        )
        logger.info("Lloyd converged in %d iterations.", int(solution.n_iters))
        _log_and_save(
            solution,
            lloyd_dir,
            "Lloyd   ",
            # all_data,
            config.compute.n_images_in_parallel,
            config.n_classes,
            logger,
        )
        solutions["lloyd"] = solution

    # --- Hartigan ---
    if config.runs_hartigan:
        hartigan_dir = output_dir / "hartigan"
        _mkbasedir(hartigan_dir)
        logger.info(
            "Running Hartigan 2D classification (n_classes=%d, max_iters=%d) ...",
            config.n_classes,
            config.max_iters,
        )
        solution = Hartigan2DClass(
            max_iters=config.max_iters,
            batch_size_per_class=config.batch_size_per_class,
            toolbox=toolbox_hartigan,
        ).fit(
            key,
            relion_dataset=relion_dataset,
            downsample_box_size=config.downsample_box_size,
            whitening_filter=whitening_filter,
            diagnostic_output_dir=str(hartigan_dir / "diagnostic"),
        )
        logger.info("Hartigan converged in %d iterations.", int(solution.n_iters))
        _log_and_save(
            solution,
            hartigan_dir,
            "Hartigan",
            # all_data,
            config.compute.n_images_in_parallel,
            config.n_classes,
            logger,
        )
        solutions["hartigan"] = solution

    # --- Mini-batch Hartigan ---
    if config.runs_mb_hartigan:
        mb_hartigan_dir = output_dir / "mb_hartigan"
        _mkbasedir(mb_hartigan_dir)
        logger.info(
            "Running mini-batch Hartigan 2D classification "
            "(n_classes=%d, max_iters=%d) ...",
            config.n_classes,
            config.max_iters,
        )
        subset_batch_size = max(1, (config.batch_size_per_class * config.n_classes) // 20)
        solution = MBHartigan2DClass(
            max_iters=config.max_iters,
            batch_size_per_class=config.batch_size_per_class,
            subset_batch_size=subset_batch_size,
            toolbox=toolbox_lloyd,
        ).fit(
            key,
            relion_dataset=relion_dataset,
            downsample_box_size=config.downsample_box_size,
            whitening_filter=whitening_filter,
            diagnostic_output_dir=str(mb_hartigan_dir / "diagnostic"),
        )
        logger.info(
            "Mini-batch Hartigan converged in %d iterations.", int(solution.n_iters)
        )
        _log_and_save(
            solution,
            mb_hartigan_dir,
            "MBHart  ",
            # all_data,
            config.compute.n_images_in_parallel,
            config.n_classes,
            logger,
        )
        solutions["mb_hartigan"] = solution

    # --- Cross-algorithm agreement metrics (only when multiple methods ran) ---
    pairs = [
        ("lloyd", "hartigan"),
        ("lloyd", "mb_hartigan"),
        ("hartigan", "mb_hartigan"),
    ]
    for a, b in pairs:
        if a in solutions and b in solutions:
            a_np = np.array(solutions[a].assignments)
            b_np = np.array(solutions[b].assignments)
            nmi = normalized_mutual_info(a_np, b_np)
            ari = adjusted_rand_index(a_np, b_np)
            logger.info("NMI (%s vs %s): %.6f   ARI: %.6f", a, b, nmi, ari)

    logger.info("Done.")


def main_cli() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=yaml.dump(Class2DConfig.model_json_schema(), indent=4),
    )
    main(add_args(parser).parse_args())


if __name__ == "__main__":
    main_cli()
