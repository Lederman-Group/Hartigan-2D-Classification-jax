import equinox as eqx
from cryospax import RelionParticleDataset
from jaxtyping import Array, Float, Int, PRNGKeyArray

from hartigan_2dclass.grid_search import FourierSpaceHierarchicaSE3CorrSearch
from hartigan_2dclass.operators import FourierMask


class Class2DSolution(eqx.Module):
    """Data class to hold the solution of MRA clustering."""

    class_averages: Float[Array, "n_classes y_dim x_dim"]
    assignments: Int[Array, " n_images"]
    angles: Float[Array, "n_images n_classes"]
    shifts: Float[Array, "n_images n_classes 2"]
    n_iters: Int[Array, ""]


class Abstract2DClass(eqx.Module):
    max_iters: eqx.AbstractVar[int]
    batch_size_per_class: eqx.AbstractVar[int]
    n_classes: eqx.AbstractVar[int]
    se3_grid_search: FourierSpaceHierarchicaSE3CorrSearch

    def fit(
        self,
        key: PRNGKeyArray,
        relion_dataset: RelionParticleDataset,
        mask_operator: FourierMask,
        ds_box_size: int | None = None,
        *,
        n_images_in_parallel: int = 1,
        n_classes_in_parallel: int = 1,
        n_angles_in_parallel: int = 1,
        n_shifts_in_parallel: int = 1,
        diagnostic_output_dir: str | None = None,
    ):
        raise NotImplementedError
