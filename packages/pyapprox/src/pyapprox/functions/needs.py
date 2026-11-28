"""What a caller will ask of a function at one point."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Needs:
    """What will be asked of a function at one point.

    An evaluation told its needs keeps what answering them takes (a
    forward state for derivatives, a first-order adjoint for Hessian
    products) and computes nothing until asked. A request it was not told
    of may be refused.

    Attributes
    ----------
    value : bool
        The value.
    gradient : bool
        The gradient.
    hvp : bool
        Hessian-vector products, for one direction or a block.
    tangent : bool
        Jacobian-vector products.
    """

    value: bool = True
    gradient: bool = False
    hvp: bool = False
    tangent: bool = False
