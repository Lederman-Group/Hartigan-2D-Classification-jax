# #!/usr/bin/env python3
# """
# Run 2D classification on a RELION particle dataset using Lloyd, Hartigan,
# and/or mini-batch Hartigan k-means.  Each algorithm is controlled by a boolean
# flag in the config; results are saved and metrics logged immediately after each
# algorithm finishes.

# Output layout::

#     output_dir/
#     ├── lloyd/                        # present only when runs_lloyd: true
#     │   ├── class_averages.npy        # (n_classes, H, W), real-space
#     │   ├── assignments.npy           # (n_images,), int
#     │   ├── angles.npy                # (n_images, n_classes), float
#     │   ├── shifts.npy                # (n_images, n_classes, 2), float
#     │   ├── populations.npy           # (n_classes,), int
#     │   └── recon_errors.npy          # (n_images,), float
#     ├── hartigan/                     # present only when runs_hartigan: true
#     │   └── ...
#     ├── mb_hartigan/                  # present only when runs_mb_hartigan: true
#     │   └── ...
#     ├── <config_basename>.yaml
#     └── YYYY-MM-DD-HH.log
# """

# import argparse
# import datetime
# import logging
# import shutil
# import sys
# from pathlib import Path
# from typing import Optional

# import cryojax.ndimage as cxim
# import equinox as eqx
# import jax.numpy as jnp
# import jax.random as jr
# import numpy as np
# import yaml
# from cryospax import RelionParticleDataset, RelionParticleParameterFile
# from pydantic import BaseModel, Field, PositiveInt

# from ..class2d import Hartigan2DClass, Lloyd2DClass, MBHartigan2DClass
# from ..class2d._base_classes import Class2DSolution
# from ..grid_search import FourierSpaceHierarchicaSE3CorrSearch
# from ..metrics import (
#     adjusted_rand_index,
#     compute_recon_errors,
#     mean_pairwise_ncc,
#     n_sparse_classes,
#     normalized_mutual_info,
#     population_entropy,
# )
# from ..operators import FourierMask


# # ---------------------------------------------------------------------------
# # Configuration schema
# # ---------------------------------------------------------------------------


# class PoseSearchConfig(BaseModel):
#     """Parameters for the SE3 hierarchical pose search."""

#     base_resolution: PositiveInt = Field(
#         1, description="Base resolution for the angle grid."
#     )
#     n_candidates: PositiveInt = Field(
#         6, description="Number of candidate poses kept at each refinement round."
#     )
#     n_rounds: PositiveInt = Field(
#         4, description="Number of hierarchical refinement rounds."
#     )


# class Class2DConfig(BaseModel, extra="forbid"):
#     """Parameters for running 2D classification."""

#     # --- Data ---
#     path_to_dataset: Path = Field(
#         description="Path to the RELION project directory that contains the star file."
#     )
#     starfile_name: str = Field(
#         "particles.star",
#         description="Name of the RELION star file inside path_to_dataset.",
#     )

#     # --- Which algorithms to run ---
#     runs_lloyd: bool = Field(True, description="Run Lloyd 2D classification.")
#     runs_hartigan: bool = Field(True, description="Run Hartigan 2D classification.")
#     runs_mb_hartigan: bool = Field(
#         False, description="Run mini-batch Hartigan 2D classification."
#     )

#     # --- Classification ---
#     n_classes: PositiveInt = Field(10, description="Number of 2D classes.")
#     max_iters: PositiveInt = Field(100, description="Maximum number of iterations.")
#     batch_size_per_class: PositiveInt = Field(
#         100, description="Particles per class used to build the working subset."
#     )

#     # --- Parallelism ---
#     rng_seed: int = Field(42, description="Random seed for reproducibility.")

#     # --- Parallelism ---
#     n_images_in_parallel: PositiveInt = Field(
#         100, description="Images processed in parallel."
#     )
#     n_classes_in_parallel: PositiveInt = Field(
#         1, description="Classes processed in parallel during pose search."
#     )
#     n_angles_in_parallel: PositiveInt = Field(
#         1, description="Angles processed in parallel during pose search."
#     )
#     n_shifts_in_parallel: PositiveInt = Field(
#         1, description="Shifts processed in parallel during pose search."
#     )

#     # --- Pose search ---
#     pose_search: PoseSearchConfig = Field(default_factory=PoseSearchConfig)

#     # --- Mask ---
#     mask_radius: Optional[PositiveInt] = Field(
#         None,
#         description=(
#             "Radius of the circular cosine mask in pixels. " "Defaults to box_size // 2." # noqa: E501
#         ),
#     )
#     mask_rolloff_width: float = Field(
#         1.0, description="Rolloff width (in pixels) for the cosine mask taper."
#     )

#     # --- Output ---
#     output_dir: Path = Field(description="Directory to write all outputs into.")
#     overwrite: bool = Field(
#         False, description="Allow overwriting an existing output_dir."
#     )


# # ---------------------------------------------------------------------------
# # CTF computation
# # ---------------------------------------------------------------------------


# @eqx.filter_vmap(in_axes=(eqx.if_array(0), None))
# def _compute_ctf(transfer_theory, image_config):
#     frequency_grid = image_config.get_frequency_grid(physical=True, full=True)
#     return transfer_theory.ctf(
#         frequency_grid,
#         wavelength_in_angstroms=image_config.wavelength_in_angstroms,
#         phase_shift=transfer_theory.phase_shift,
#         amplitude_contrast_ratio=transfer_theory.amplitude_contrast_ratio,
#         outputs_exp=False,
#     )


# # ---------------------------------------------------------------------------
# # Helpers
# # ---------------------------------------------------------------------------


# def _mkbasedir(path: Path) -> None:
#     path.mkdir(parents=True, exist_ok=True)


# def _setup_logger(log_path: Path) -> logging.Logger:
#     logger = logging.getLogger("run_2d_classification")
#     logger.setLevel(logging.INFO)
#     fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
#     fh = logging.FileHandler(log_path, mode="a")
#     fh.setFormatter(fmt)
#     logger.addHandler(fh)
#     sh = logging.StreamHandler(sys.stdout)
#     sh.setFormatter(fmt)
#     logger.addHandler(sh)
#     return logger


# def _log_and_save(
#     solution: Class2DSolution,
#     out_dir: Path,
#     label: str,
#     images_fft,
#     ctfs,
#     mask_operator: FourierMask,
#     image_config,
#     n_images_in_parallel: int,
#     n_classes: int,
#     logger: logging.Logger,
# ) -> None:
#     """Compute per-algorithm metrics, log them, and save all arrays."""
#     centroids_np = np.array(solution.class_averages)
#     assignments_np = np.array(solution.assignments)
#     angles_np = np.array(solution.angles)
#     shifts_np = np.array(solution.shifts)

#     populations = np.array(jnp.bincount(solution.assignments, minlength=n_classes))
#     logger.info("%s  populations: %s", label, populations.tolist())

#     # --- Per-algorithm metrics ---
#     entropy = population_entropy(populations)
#     n_sparse = n_sparse_classes(populations)
#     ncc = mean_pairwise_ncc(centroids_np)

#     logger.info("%s  population entropy:       %.6f nats", label, entropy)
#     logger.info("%s  sparse classes (<1%%):    %d / %d", label, n_sparse, n_classes)
#     logger.info("%s  mean pairwise class NCC:  %.6f", label, ncc)

#     centroids_fft = cxim.fftn(jnp.array(centroids_np), axes=(-2, -1))
#     recon_errors = np.array(
#         compute_recon_errors(
#             images_fft,
#             ctfs,
#             centroids_fft,
#             solution.assignments,
#             solution.angles,
#             solution.shifts,
#             mask_operator,
#             image_config,
#             n_images_in_parallel,
#         )
#     )
#     logger.info("%s  mean reconstruction error: %.6e", label, recon_errors.mean())

#     # --- Save ---
#     np.save(out_dir / "class_averages.npy", centroids_np)
#     np.save(out_dir / "assignments.npy", assignments_np)
#     np.save(out_dir / "angles.npy", angles_np)
#     np.save(out_dir / "shifts.npy", shifts_np)
#     np.save(out_dir / "populations.npy", populations)
#     np.save(out_dir / "recon_errors.npy", recon_errors)
#     logger.info("%s  results written to %s", label, out_dir)


# # ---------------------------------------------------------------------------
# # Main logic
# # ---------------------------------------------------------------------------


# def add_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
#     parser.add_argument(
#         "--config",
#         type=str,
#         required=True,
#         help="Path to a YAML config file (see --help epilog for schema).",
#     )
#     return parser


# def main(args) -> None:
#     with open(args.config, "r") as f:
#         config = Class2DConfig(**yaml.safe_load(f))

#     if not (config.runs_lloyd or config.runs_hartigan or config.runs_mb_hartigan):
#         raise ValueError(
#             "At least one of runs_lloyd, runs_hartigan, runs_mb_hartigan must be true."
#         )

#     output_dir = config.output_dir
#     if output_dir.exists() and not config.overwrite:
#         raise FileExistsError(
#             f"Output directory '{output_dir}' already exists. "
#             "Set overwrite: true in the config to allow overwriting."
#         )
#     _mkbasedir(output_dir)

#     log_name = datetime.datetime.now().strftime("%Y-%m-%d-%H") + ".log"
#     logger = _setup_logger(output_dir / log_name)

#     shutil.copy(args.config, output_dir / Path(args.config).name)
#     logger.info("Config copied to %s", output_dir / Path(args.config).name)

#     # --- Load dataset ---
#     star_path = config.path_to_dataset / config.starfile_name
#     logger.info("Loading dataset from %s", star_path)

#     parameter_file = RelionParticleParameterFile(
#         str(star_path),
#         options={"broadcasts_image_config": False},
#     )
#     relion_dataset = RelionParticleDataset(
#         parameter_file,
#         path_to_relion_project=str(config.path_to_dataset),
#     )
#     image_config = parameter_file[0]["image_config"]

#     coordinate_grid = image_config.get_coordinate_grid(physical=False)

#     mask_radius = config.mask_radius or (coordinate_grid.shape[0] // 2)
#     mask_operator = FourierMask(
#         cxim.CircularCosineMask(
#             coordinate_grid,
#             radius=mask_radius,
#             rolloff_width=config.mask_rolloff_width,
#         ).get()
#     )
#     logger.info(
#         "Mask: circular cosine, radius=%d px, rolloff=%.1f",
#         mask_radius,
#         config.mask_rolloff_width,
#     )

#     box_size = coordinate_grid.shape[0]
#     shift_search_area = cxim.Rectangular2DCosineMask(
#         coordinate_grid,
#         x_width=box_size // 3,
#         y_width=box_size // 3,
#         rolloff_width=0.1,
#     ).get()

#     logger.info("Loading images and computing CTFs ...")
#     relion_stack = relion_dataset[:]
#     images = jnp.asarray(relion_stack["images"])
#     transfer_theory = relion_stack["parameters"]["transfer_theory"]
#     ctfs = _compute_ctf(transfer_theory, image_config)
#     logger.info(
#         "Loaded %d images, box size %dx%d",
#         images.shape[0],
#         images.shape[1],
#         images.shape[2],
#     )

#     images_fft = cxim.fftn(images, axes=(-2, -1))

#     # --- Build shared objects ---
#     key = jr.key(config.rng_seed)

#     se3_grid_search = FourierSpaceHierarchicaSE3CorrSearch(
#         image_config=image_config,
#         shift_search_area=shift_search_area,
#         base_res=config.pose_search.base_resolution,
#         n_candidates=config.pose_search.n_candidates,
#         n_rounds=config.pose_search.n_rounds,
#     )

#     fit_kwargs = dict(
#         images=images,
#         ctfs=ctfs,
#         mask_operator=mask_operator,
#         image_config=image_config,
#         n_images_in_parallel=config.n_images_in_parallel,
#         n_classes_in_parallel=config.n_classes_in_parallel,
#         n_angles_in_parallel=config.n_angles_in_parallel,
#         n_shifts_in_parallel=config.n_shifts_in_parallel,
#     )

#     common_kwargs = dict(
#         max_iters=config.max_iters,
#         batch_size_per_class=config.batch_size_per_class,
#         n_classes=config.n_classes,
#         se3_grid_search=se3_grid_search,
#     )

#     metric_kwargs = dict(
#         images_fft=images_fft,
#         ctfs=ctfs,
#         mask_operator=mask_operator,
#         image_config=image_config,
#         n_images_in_parallel=config.n_images_in_parallel,
#         n_classes=config.n_classes,
#         logger=logger,
#     )

#     solutions: dict[str, Class2DSolution] = {}

#     # --- Lloyd ---
#     if config.runs_lloyd:
#         lloyd_dir = output_dir / "lloyd"
#         _mkbasedir(lloyd_dir)
#         logger.info(
#             "Running Lloyd 2D classification " "(n_classes=%d, max_iters=%d) ...",
#             config.n_classes,
#             config.max_iters,
#         )
#         solution = Lloyd2DClass(**common_kwargs).fit(
#             key=key,
#             diagnostic_output_dir=str(lloyd_dir / "diagnostic"),
#             **fit_kwargs,
#         )
#         logger.info("Lloyd converged in %d iterations.", int(solution.n_iters))
#         _log_and_save(solution, lloyd_dir, "Lloyd   ", **metric_kwargs)
#         solutions["lloyd"] = solution

#     # --- Hartigan ---
#     if config.runs_hartigan:
#         hartigan_dir = output_dir / "hartigan"
#         _mkbasedir(hartigan_dir)
#         logger.info(
#             "Running Hartigan 2D classification " "(n_classes=%d, max_iters=%d) ...",
#             config.n_classes,
#             config.max_iters,
#         )
#         solution = Hartigan2DClass(**common_kwargs).fit(
#             key=key,
#             diagnostic_output_dir=str(hartigan_dir / "diagnostic"),
#             **fit_kwargs,
#         )
#         logger.info("Hartigan converged in %d iterations.", int(solution.n_iters))
#         _log_and_save(solution, hartigan_dir, "Hartigan", **metric_kwargs)
#         solutions["hartigan"] = solution

#     # --- Mini-batch Hartigan ---
#     if config.runs_mb_hartigan:
#         mb_hartigan_dir = output_dir / "mb_hartigan"
#         _mkbasedir(mb_hartigan_dir)
#         logger.info(
#             "Running mini-batch Hartigan 2D classification "
#             "(n_classes=%d, max_iters=%d) ...",
#             config.n_classes,
#             config.max_iters,
#         )
#         subset_batch_size = (config.batch_size_per_class * config.n_classes) // 20
#         solution = MBHartigan2DClass(
#             subset_batch_size=subset_batch_size, **common_kwargs
#         ).fit(
#             key=key,
#             diagnostic_output_dir=str(mb_hartigan_dir / "diagnostic"),
#             **fit_kwargs,
#             batch_mode="mini-batch",
#         )
#         logger.info(
#             "Mini-batch Hartigan converged in %d iterations.", int(solution.n_iters)
#         )
#         _log_and_save(solution, mb_hartigan_dir, "MBHart  ", **metric_kwargs)
#         solutions["mb_hartigan"] = solution

#     # --- Cross-algorithm agreement metrics (only when multiple methods ran) ---
#     pairs = [
#         ("lloyd", "hartigan"),
#         ("lloyd", "mb_hartigan"),
#         ("hartigan", "mb_hartigan"),
#     ]
#     for a, b in pairs:
#         if a in solutions and b in solutions:
#             a_np = np.array(solutions[a].assignments)
#             b_np = np.array(solutions[b].assignments)
#             nmi = normalized_mutual_info(a_np, b_np)
#             ari = adjusted_rand_index(a_np, b_np)
#             logger.info("NMI (%s vs %s): %.6f   ARI: %.6f", a, b, nmi, ari)

#     logger.info("Done.")


# def main_cli() -> None:
#     parser = argparse.ArgumentParser(
#         description=__doc__,
#         formatter_class=argparse.RawDescriptionHelpFormatter,
#         epilog=yaml.dump(Class2DConfig.model_json_schema(), indent=4),
#     )
#     main(add_args(parser).parse_args())


# if __name__ == "__main__":
#     main_cli()
