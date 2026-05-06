import equinox as eqx
from cryojax.simulator import BasicImageConfig

from hartigan_2dclass.operators import FourierMask


class BaseClassAssignment(eqx.Module):
    """Base class for cluster assignment in K-means clustering."""

    image_config: eqx.AbstractVar[BasicImageConfig]
    mask_operator: eqx.AbstractVar[FourierMask]
