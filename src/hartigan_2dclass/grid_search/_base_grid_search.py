import equinox as eqx

from hartigan_2dclass.operators import AbstractMask


class AbstractGridSearch(eqx.Module, strict=True):
    mask_operator: AbstractMask
    