"""
Karhunen-Loève Expansion (KLE) implementations.

This module provides KLE protocols and implementations for representing
random fields as truncated eigenfunction expansions.

Key Protocols
-------------
- KLEProtocol: Base protocol for KLE implementations
- KLEEigenSolverProtocol: How MeshKLE computes its eigenpairs

Key Classes
-----------
- MeshKLE: Kernel-based KLE computed from mesh coordinates and a kernel
- GalerkinKLE: KLE via Galerkin projection (generalized eigenproblem)
- SPDEMaternKLE: SPDE-based KLE for Matern fields (sparse, O(N) memory)
- DataDrivenKLE: SVD-based KLE computed from field samples
- NystromKLE: KLE evaluable away from its collocation points
- PrecomputedKLE: KLE built from an already-computed basis

Persistence
-----------
- save_kle / load_kle: store a basis and reload it without re-solving
- save_nystrom_kle / load_nystrom_kle: the same for a Nystrom basis,
  keeping the extension matrix so the reload still evaluates at new
  points rather than only where it was stored

Reduction
---------
- KLEEncoder: the same basis read as a reduction rather than as an
  expansion, so a KLE can be used where an encoder is wanted. Composed
  rather than folded into the KLE classes, because a lognormal
  expansion has no linear inverse and so simply has no encoder.
- fit_kle_encoder: build one from snapshots in a single call, with the
  metric, eigensolver and truncation policy all still injectable.

Multifidelity
-------------
- nystrom_kle_on_mesh / nystrom_kles_on_meshes: extend one Nystrom basis
  to other meshes, so every fidelity expands the same field from the same
  coefficients instead of each solving its own eigenproblem

Eigensolvers
------------
Injected into MeshKLE to control how the eigenproblem is solved.

- DenseEigenSolver: assembles the kernel matrix; O(N^2) memory
- PivotedCholeskyEigenSolver: matrix-free, low-rank factorization
- RandomizedEigenSolver: matrix-free, randomized subspace iteration

The convention every solver must return (finalize_eigenpairs), the
snapshot eigensolvers DataDrivenKLE is given, the snapshot sources and
basis operators for data too large to hold, and the truncation rules
live in :mod:`pyapprox.linalg.lowrank`, since none of them is specific
to random fields.

Utilities
---------
- adjust_sign_eig: Ensure sign consistency of eigenvectors

Analytical
----------
- AnalyticalExponentialKLE1D: Analytical KLE for 1D exponential kernel
"""

from pyapprox.linalg.eigenvector_signs import adjust_sign_eig

from .analytical import AnalyticalExponentialKLE1D
from .data_driven_kle import DataDrivenKLE
from .eigensolvers import (
    DenseEigenSolver,
    KLEEigenSolverProtocol,
    PivotedCholeskyEigenSolver,
    RandomizedEigenSolver,
)
from .encoder import KLEEncoder, fit_kle_encoder
from .galerkin_kle import GalerkinKLE
from .io import load_kle, load_nystrom_kle, save_kle, save_nystrom_kle
from .mesh_kle import MeshKLE
from .multifidelity import nystrom_kle_on_mesh, nystrom_kles_on_meshes
from .nystrom_kle import NystromKLE, create_nystrom_kle
from .periodic_random_field import PeriodicReiszGaussianRandomField
from .precomputed_kle import PrecomputedKLE
from .protocols import KLEProtocol
from .spde_kle import SPDEMaternKLE

__all__ = [
    # Protocols
    "KLEProtocol",
    "KLEEigenSolverProtocol",
    # Core
    "MeshKLE",
    "GalerkinKLE",
    "SPDEMaternKLE",
    "DataDrivenKLE",
    "NystromKLE",
    "create_nystrom_kle",
    "PrecomputedKLE",
    # Reduction
    "KLEEncoder",
    "fit_kle_encoder",
    # Persistence
    "save_kle",
    "load_kle",
    "save_nystrom_kle",
    "load_nystrom_kle",
    # Multifidelity
    "nystrom_kle_on_mesh",
    "nystrom_kles_on_meshes",
    # Eigensolvers
    "DenseEigenSolver",
    "PivotedCholeskyEigenSolver",
    "RandomizedEigenSolver",
    # Periodic random fields
    "PeriodicReiszGaussianRandomField",
    # Utilities
    "adjust_sign_eig",
    # Analytical
    "AnalyticalExponentialKLE1D",
]
