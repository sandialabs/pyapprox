"""ROL parameters for fitting SUPN surrogates, from Morrow et al. (2025)."""

from pyapprox.util.optional_deps import missing_dependency_message

try:
    import pyrol
except ImportError as err:
    raise ImportError(
        missing_dependency_message("rol-python", __name__, "rol")
    ) from err


def supn_paper_rol_parameter_list() -> pyrol.ParameterList:
    """ROL parameters matching Morrow et al. (2025, Section 4).

    A truncated-CG trust region preconditioned by a secant (L-BFGS)
    approximation, with a large initial radius, sharp radius shrinking,
    and gradient and step tolerances of 5e-5 within 500 iterations.

    Returns
    -------
    pyrol.ParameterList
        Parameters for
        :class:`~pyapprox.optimization.minimize.rol.rol_solver.BackendRolSolver`.

    Examples
    --------
    >>> from pyapprox.optimization.minimize.adam.backend_adam import BackendAdam
    >>> from pyapprox.optimization.minimize.chained.chained import Chained
    >>> from pyapprox.optimization.minimize.rol.rol_solver import (
    ...     BackendRolSolver,
    ... )
    >>> rol = BackendRolSolver(bkd, parameters=supn_paper_rol_parameter_list())
    >>> fitter = SUPNMSEFitter(bkd)
    >>> fitter.set_optimizer(Chained(BackendAdam(bkd, lr=1e-3, maxiter=500), rol))
    """
    params = pyrol.ParameterList()

    params["General"] = pyrol.ParameterList()
    params["General"]["Output Level"] = 1
    # ROL reads "Secant" (case-sensitive); a "secant" sublist is ignored.
    params["General"]["Secant"] = pyrol.ParameterList()
    params["General"]["Secant"]["Use as Preconditioner"] = True

    params["Status Test"] = pyrol.ParameterList()
    params["Status Test"]["Iteration Limit"] = 500
    params["Status Test"]["Gradient Tolerance"] = 5e-5
    params["Status Test"]["Step Tolerance"] = 5e-5

    params["Step"] = pyrol.ParameterList()
    params["Step"]["Trust Region"] = pyrol.ParameterList()
    trust_region = params["Step"]["Trust Region"]
    trust_region["Subproblem Solver"] = "Truncated CG"
    trust_region["Initial Radius"] = 100.0
    trust_region["Radius Growing Threshold"] = 0.5
    trust_region["Radius Shrinking Rate (Negative rho)"] = 0.01
    trust_region["Radius Shrinking Rate (Positive rho)"] = 0.01

    return params
