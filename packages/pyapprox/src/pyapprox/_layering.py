"""The intended package graph: what each top-level package may import.

This module is the single source of truth for package levels.
``scripts/generate_layering.py`` turns it into the generated contracts in
``.importlinter`` (one ``layers`` contract and one contract per
distribution) and the level table in
``docs/conventions/package_layering.md``; a test fails when either differs
from what this module generates. Edit this module, rerun the script, and
commit all three together.

It imports nothing, so tooling can load it without importing pyapprox.

A package's level is the length of its longest dependency path down to
``util`` (level 0). A package imports only packages on lower levels;
packages on one level are independent of each other.
"""

# Package -> the packages it imports directly, besides util. A package
# listed here that does not exist yet is planned; it still fixes the levels
# of the packages above it, and it enters the generated contracts when its
# directory is created. ``coupling`` is the core of ``pde/coupling``, kept
# there and checked by its own hand-written contracts.
TARGET: dict[str, tuple[str, ...]] = {
    "util": (),
    "linalg": (),
    "functions": (),
    "evaluation": ("functions",),
    "multiindex": (),
    "risk": (),
    "kernels": (),
    "implicitfunction": ("functions", "linalg"),
    "polynomials": ("functions",),
    "optimization": ("functions",),
    "riskopt": ("optimization", "functions"),
    "probability": ("functions", "linalg"),
    "quadrature": ("multiindex",),
    "randomfields": ("linalg",),
    "ode": ("implicitfunction", "functions", "linalg"),
    "bases": ("polynomials", "multiindex", "functions", "linalg"),
    "inverse": ("probability", "functions", "linalg"),
    "statest": ("optimization", "functions"),
    "coupling": ("ode", "implicitfunction", "polynomials", "linalg"),
    "pde": (
        "coupling",
        "ode",
        "implicitfunction",
        "polynomials",
        "functions",
        "linalg",
    ),
    "surrogates": (
        "bases",
        "quadrature",
        "kernels",
        "multiindex",
        "polynomials",
        "probability",
        "risk",
        "optimization",
        "functions",
        "linalg",
    ),
    "expdesign": (
        "inverse",
        "riskopt",
        "optimization",
        "probability",
        "risk",
        "functions",
        "linalg",
    ),
    "generative": (
        "ode",
        "polynomials",
        "surrogates",
        "optimization",
        "probability",
        "functions",
        "linalg",
    ),
    "sysid": (
        "ode",
        "implicitfunction",
        "surrogates",
        "bases",
        "optimization",
        "functions",
    ),
    "bayesopt": ("surrogates", "optimization", "functions"),
    "sensitivity": ("surrogates", "quadrature", "multiindex", "probability"),
}

# TARGET packages that live inside another package rather than at the top
# level -> their directory under pyapprox/.
LOCATIONS: dict[str, str] = {"coupling": "pde/coupling"}

# Distribution (wheel, without the "pyapprox-" prefix) -> its packages,
# lowest first. Every TARGET package is in exactly one. A distribution's
# dependencies are derived from TARGET, never listed; the "pyapprox"
# metapackage depends on all of them.
DISTRIBUTIONS: dict[str, tuple[str, ...]] = {
    "core": ("util", "linalg", "functions", "optimization"),
    "probability": ("probability", "risk", "randomfields"),
    "ode": ("implicitfunction", "ode"),
    "approximation": ("multiindex", "polynomials", "quadrature", "bases", "kernels"),
    "surrogates": ("surrogates",),
    "pde": ("coupling", "pde"),
    "evaluation": ("evaluation",),
    "uq": (
        "riskopt",
        "inverse",
        "statest",
        "expdesign",
        "sensitivity",
        "generative",
        "sysid",
        "bayesopt",
    ),
}

# Module imports that exist today and break the levels. Only allowed to
# shrink: an entry goes in the change that removes its import, since an
# exception that matches no import fails the contract.
LEVEL_EXCEPTIONS: tuple[tuple[str, str], ...] = (
    # Kernels read the Derivatives bundle; their own bundle removes these.
    ("pyapprox.kernels.base", "pyapprox.functions.derivatives"),
    ("pyapprox.kernels.constant", "pyapprox.functions.derivatives"),
    ("pyapprox.kernels.iid_gaussian_noise", "pyapprox.functions.derivatives"),
    ("pyapprox.kernels.kernel_on_dimensions", "pyapprox.functions.derivatives"),
    ("pyapprox.kernels.matern", "pyapprox.functions.derivatives"),
    ("pyapprox.kernels.nugget", "pyapprox.functions.derivatives"),
    ("pyapprox.kernels.protocols", "pyapprox.functions.derivatives"),
    ("pyapprox.kernels.scalings", "pyapprox.functions.derivatives"),
    # Univariate Leja builds optimizer types; an injected optimizer
    # protocol it owns removes these.
    ("pyapprox.polynomials.leja.protocols", "pyapprox.optimization.formulation"),
    ("pyapprox.polynomials.leja.protocols", "pyapprox.optimization.iterate"),
    (
        "pyapprox.polynomials.leja.univariate",
        "pyapprox.optimization.backend_objective",
    ),
    ("pyapprox.polynomials.leja.univariate", "pyapprox.optimization.formulation"),
    ("pyapprox.polynomials.leja.univariate", "pyapprox.optimization.iterate"),
    # Derivative checks build linear operators from linalg.
    (
        "pyapprox.functions.derivative_checks.bundle_checks",
        "pyapprox.linalg.backend_dense",
    ),
    (
        "pyapprox.functions.derivative_checks.bundle_checks",
        "pyapprox.linalg.operators",
    ),
    ("pyapprox.functions.derivative_checks.space_checks", "pyapprox.linalg.operators"),
    # Lebesgue box rules built from Legendre Gauss rules; callers will pass
    # the rules in.
    ("pyapprox.quadrature.subset_rules", "pyapprox.polynomials.univariate.gauss_rule"),
    (
        "pyapprox.quadrature.subset_rules",
        "pyapprox.polynomials.univariate.globalpoly.jacobi",
    ),
    # expdesign builds its Gauss rules from marginals; it will take points
    # and weights through a protocol it owns.
    (
        "pyapprox.expdesign.quadrature.gaussian",
        "pyapprox.surrogates.affine.marginal_quadrature",
    ),
    (
        "pyapprox.expdesign.quadrature.strategies",
        "pyapprox.surrogates.affine.marginal_quadrature",
    ),
)

# Module imports that exist today and cross a distribution boundary the
# levels allow. Only allowed to shrink, as above.
DISTRIBUTION_EXCEPTIONS: tuple[tuple[str, str], ...] = (
    # KLE builders and a covariance protocol; the field map will own its
    # protocols and the builders move to benchmarks.
    ("pyapprox.pde.field_maps.kle_factory", "pyapprox.randomfields.galerkin_kle"),
    ("pyapprox.pde.field_maps.kle_factory", "pyapprox.randomfields.mesh_kle"),
    ("pyapprox.pde.galerkin.noise_mass", "pyapprox.probability.protocols.covariance"),
    # The Bayesian fitter's Gaussian conditioning, until it moves to
    # probability.
    (
        "pyapprox.surrogates.affine.expansions.fitters.bayesian",
        "pyapprox.inverse.conjugate",
    ),
    # A result-store protocol named from evaluation; sparse grids will own it.
    (
        "pyapprox.surrogates.sparsegrids.sequence_lookup",
        "pyapprox.evaluation.protocols",
    ),
)


def levels() -> dict[str, int]:
    """Return each TARGET package's level.

    Raises
    ------
    ValueError
        If TARGET has a cycle or names a package it does not define.
    """
    memo: dict[str, int] = {}

    def level(package: str, path: tuple[str, ...]) -> int:
        if package in path:
            cycle = " -> ".join(path + (package,))
            raise ValueError(f"cycle in TARGET: {cycle}")
        if package not in TARGET:
            raise ValueError(f"{path[-1]} imports {package}, which TARGET lacks")
        if package not in memo:
            if package == "util":
                memo[package] = 0
            else:
                below = [level(dep, path + (package,)) for dep in TARGET[package]]
                memo[package] = 1 + max(below, default=0)
        return memo[package]

    for package in TARGET:
        level(package, ())
    return memo


def distribution_of() -> dict[str, str]:
    """Return the distribution each TARGET package ships in.

    Raises
    ------
    ValueError
        If a package is in no distribution or in two, or a distribution
        lists a package TARGET lacks.
    """
    home: dict[str, str] = {}
    for distribution, packages in DISTRIBUTIONS.items():
        for package in packages:
            if package not in TARGET:
                raise ValueError(f"{distribution} lists {package}, which TARGET lacks")
            if package in home:
                raise ValueError(f"{package} is in {home[package]} and {distribution}")
            home[package] = distribution
    missing = sorted(set(TARGET) - set(home))
    if missing:
        raise ValueError(f"packages in no distribution: {missing}")
    return home


def allowed_distributions() -> dict[str, set[str]]:
    """Return, per distribution, itself and every distribution it may import.

    A distribution may import those its packages' TARGET dependencies ship
    in, and theirs in turn.

    Raises
    ------
    ValueError
        If a distribution would import one listed after it in
        DISTRIBUTIONS, which would make the order a lie or form a cycle.
    """
    home = distribution_of()
    direct: dict[str, set[str]] = {name: set() for name in DISTRIBUTIONS}
    for package, deps in TARGET.items():
        direct[home[package]] |= {home[dep] for dep in deps} - {home[package]}
    order = list(DISTRIBUTIONS)
    for name, imported in direct.items():
        later = sorted(d for d in imported if order.index(d) > order.index(name))
        if later:
            raise ValueError(f"distribution {name} imports later {later}")
    closed: dict[str, set[str]] = {}
    for name in order:
        reach = {name}
        for dep in direct[name]:
            reach |= closed[dep]
        closed[name] = reach
    return closed
