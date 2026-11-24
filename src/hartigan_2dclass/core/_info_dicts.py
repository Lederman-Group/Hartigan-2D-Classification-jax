from typing import TypedDict

import equinox as eqx
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float, Int

from hartigan_2dclass.operators import FourierMask


class Class2DAverage(eqx.Module):
    """
    This class represents the solution to the solution of the following least squares
    problem:

    $$\arg \min_{\mu} \sum_{i=1}^n \|x_i - A_i \mu\|$$, where $x_i \in \mathbb{C}^{d}$ are
    cryo-EM images in Fourier space, $A_i$ are linear operators that apply the CTF,
    an in-plane rotation, and an in-plane shift, and $\mu \in \mathbb{C}^{d}$ is
    the class average in Fourier space.

    The solution to this problem is given by

    $$ \left(\sum_{i} A_i^* A_i\right) \mu =  \sum_{i} A_i^* x_i $$.

    ** Attributes:**
    - `lhs`: The left hand side of the above equation, i.e., $\sum_{i} A_i^* A_i$.
    - `rhs`: The right hand side of the above equation, i.e., $\sum_{i} A_i^* x_i$.
    """

    lhs: Complex[Array, "y_dim x_dim"]
    rhs: Complex[Array, "y_dim x_dim"]


class Class2DCarry(TypedDict):
    """Per-image state of a 2D classification run, plus the current class averages.

    All per-image fields (`data_indices`, `assignments`, `angles`, `shifts`) are
    indexed by position in the *current* image batch, i.e. row `i` of
    `Class2DData["images_fft"]`. `data_indices[i]` is the index of that image in
    the underlying `RelionParticleDataset`, so the carry can always be re-paired
    with the right particles when data is re-extracted (e.g. at a different box
    size, or after a minibatch subset was drawn).
    """

    data_indices: Int[Array, " n_images"]
    assignments: Int[Array, " n_images"]
    angles: Float[Array, " n_images"]
    shifts: Float[Array, "n_images 2"]
    class_averages: Class2DAverage
    class_populations: Int[Array, " n_classes"]


class Class2DData(TypedDict):
    """The image data a 2D classification run operates on.

    `is_precomputed` says whether `images_fft`/`ctfs` hold the raw data or the
    per-image adjoint contributions to a class average, evaluated at some carry's
    poses (see `Class2DAveraging.precompute`):

    | field        | `is_precomputed=False` | `is_precomputed=True`                    |
    |--------------|------------------------|------------------------------------------|
    | `images_fft` | the images             | adjoint rot+shift of `ctfs * images_fft` |
    | `ctfs`       | the CTFs               | adjoint rot of `|ctfs|^2`                |

    Shapes and dtypes are the same either way, which is why the transformed
    quantities reuse these fields instead of adding new ones. Precomputed data is
    only valid for the poses it was built from: every consumer of it is
    responsible for rebuilding (or locally updating) it when `angles`/`shifts`
    change.
    """

    images_fft: Complex[Array, "n_images y_dim x_dim"]
    ctfs: Float[Array, "n_images y_dim x_dim"]
    image_config: BasicImageConfig
    mask: FourierMask
    is_precomputed: bool
