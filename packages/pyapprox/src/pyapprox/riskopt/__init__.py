"""Risk-aware optimization formulations.

Optimization problems whose objective or constraints are statistics of a
random quantity: average value at risk and minimax reformulations
(``avar``, ``minimax``), inexact objectives evaluated with an adaptive
number of samples (``inexact``), and sample-average constraints
(``sample_average``). The solvers come from ``pyapprox.optimization``.

Import from the submodules; this package re-exports nothing.
"""
