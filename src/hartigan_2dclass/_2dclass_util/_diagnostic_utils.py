import cryojax.ndimage as cxim
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib import rcParams

from hartigan_2dclass.core import Class2DCarry
from hartigan_2dclass.operators import FourierMask, LowpassFilter

from ._averaging_tool import convert_class_averages_to_array
from .toolbox import Class2DToolbox


color1 = "#1f77b4"
color2 = "#fe6100"


rcParams["font.family"] = "sans-serif"
# set font size
fs1 = 28
fs2 = 23
rcParams["font.size"] = fs1
rcParams["axes.labelsize"] = fs1
rcParams["axes.titlesize"] = fs1
rcParams["xtick.labelsize"] = fs1
rcParams["ytick.labelsize"] = fs1
rcParams["legend.fontsize"] = fs2


def plot_class_averages(
    class_averages_as_array,
    assignments,
    filename=None,
    padding_factor=1.0,
    is_fft=True,
    sorts_by_population=True,
    populations=None,
):
    n_classes = class_averages_as_array.shape[0]
    class_averages_as_array = class_averages_as_array.copy()

    if is_fft:
        class_averages_as_array = jnp.fft.irfftn(
            class_averages_as_array, axes=(-2, -1)
        ).real

    if padding_factor > 1.0:
        original_shape = (
            int(class_averages_as_array.shape[1] / padding_factor),
            int(class_averages_as_array.shape[2] / padding_factor),
        )
        batch_crop_to_shape = jax.vmap(cxim.crop_to_shape, in_axes=(0, None))
        class_averages_as_array = batch_crop_to_shape(
            class_averages_as_array, original_shape
        )

    n_cols = min(10, n_classes)
    n_rows = (n_classes + n_cols - 1) // n_cols

    fig, ax = plt.subplots(
        n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3), layout="constrained"
    )

    if populations is None:
        # `jnp.bincount` clamps rather than drops, so a -1 (unassigned) would be
        # counted toward class 0. Callers holding a carry should pass its
        # `class_populations`, which excludes them.
        populations = jnp.bincount(assignments, minlength=n_classes)

    if sorts_by_population:
        sort_idxs = jnp.argsort(populations, descending=True)
    else:
        sort_idxs = jnp.arange(n_classes)

    for i in range(n_classes):
        ax.flatten()[i].imshow(class_averages_as_array[sort_idxs[i]], cmap="gray_r")
        ax.flatten()[i].set_title(f"{populations[sort_idxs[i]]} ptcls")
        ax.flatten()[i].axis("off")

    if n_classes < n_rows * n_cols:
        for j in range(n_classes, n_rows * n_cols):
            ax.flatten()[j].axis("off")
    # do not show the plot, just save it
    if filename is not None:
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return


def plot_class_averages_from_carry(
    carry: Class2DCarry,
    toolbox: Class2DToolbox | None = None,
    filename=None,
    *,
    mask: FourierMask | None = None,
    lp_filter: LowpassFilter | None = None,
    padding_factor: float | None = None,
    sorts_by_population: bool = True,
):
    """Plot the class averages held by a carry.

    Wraps `plot_class_averages`, doing the `convert_class_averages_to_array`
    step and pulling the assignments and populations off the carry. The carry's
    own `class_populations` are used for the per-panel counts rather than
    recounting the assignments, so images left unassigned (`-1`) are not
    credited to class 0.

    The carry must have been through `Class2DToolbox.average` (or come from a
    fit); the initializers in `hartigan_2dclass.utils` leave `class_averages`
    zeroed, and plotting one of those directly gives blank panels.

    **Arguments:**

    - `carry`: The carry to plot.
    - `toolbox`: The toolbox the carry was fitted with, used only to recover
        `padding_factor` so the padded box is cropped back. Pass it whenever
        preprocessing padded the images, or give `padding_factor` directly.
    - `filename`: Where to save the figure. If `None` the figure is left open,
        which is what displays it in a notebook.
    - `mask`: Fourier mask applied to the averages. Defaults to no mask; pass
        `data["mask"]` to match what a fit's per-iteration diagnostics show.
    - `lp_filter`: Low-pass filter applied to the averages.
    - `padding_factor`: Overrides the value taken from `toolbox`.
    - `sorts_by_population`: Show the most-populated class first.
    """
    if padding_factor is None:
        padding_factor = (
            1.0 if toolbox is None else toolbox.dataset_preprocessor.padding_factor
        )

    return plot_class_averages(
        convert_class_averages_to_array(
            carry["class_averages"], mask=mask, lp_filter=lp_filter
        ),
        carry["assignments"],
        filename,
        padding_factor=padding_factor,
        is_fft=True,
        sorts_by_population=sorts_by_population,
        populations=carry["class_populations"],
    )
