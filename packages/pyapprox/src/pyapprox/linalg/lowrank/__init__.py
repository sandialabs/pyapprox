"""Low-rank decompositions of snapshot matrices and their eigenpairs.

Library code imports the leaf modules below directly; this package
re-exports nothing.

Eigenpair convention (``eigenpairs``)
-------------------------------------
- finalize_eigenpairs: undo weighting, clip, sort, reject negligible
  terms and fix signs -- the convention every eigensolver returns
- finalize_eigenpairs_with_convention: the same, also reporting the
  permutation and signs applied, for a caller holding the other factor
- sort_eigenpairs: descending sort with deterministic tie-breaking
- usable_nterms: how many eigenvalues carry variance rather than rounding

Snapshot eigensolvers (``snapshot_eigensolvers``)
-------------------------------------------------
The eigensolver seam when the covariance is a snapshot matrix rather
than a kernel. Which one applies is decided by the metric, not by the
caller.

- SVDSnapshotSolver: thin SVD; needs a diagonal metric, more accurate
- MethodOfSnapshotsSolver: Gram eigendecomposition; any SPD metric,
  never factorizes it
- RandomizedSnapshotSolver: sketched SVD; approximate, and the only one
  whose basis is sized by the request rather than by the numerical rank
- default_snapshot_eigensolver: picks between the two exact ones

Snapshots too large to hold (``snapshot_sources``)
--------------------------------------------------
A source delivers snapshots as row blocks -- every sample, a few mesh
points -- which is the orientation a Gram accumulates over. Only
RandomizedSnapshotSolver reads one: the exact solvers either symmetrize,
which needs the whole matrix, or form a Gram whose metric couples rows
across block boundaries. The others raise, naming the reason.

- SnapshotSourceProtocol: the seam a file-backed source satisfies
- ArraySnapshotSource: wraps a resident array; the reference a streaming
  source is checked against
- SnapshotSourceOperator: a source as a matrix-free operator, for the
  randomized decomposition

Bases too large to hold (``basis_operator``, ``basis_sinks``, ``basis_lift``)
-----------------------------------------------------------------------------
The other half of the same problem: a basis is (nstates, nterms), so at
a large ambient dimension it is the object that does not fit. Every use
of one here is a column selection, a column scaling, a contraction over
rows, or a dimension query -- none of which needs an array.

- BasisOperatorProtocol: those operations, as the seam
- ArrayBasis: the resident implementation, and the reference any other
  is checked against
- BasisSinkProtocol: where a basis computed one row block at a time is
  put, since the code producing it has nowhere to hold the whole
- ArrayBasisSink / MemmapBasisSink: to memory, or to a file
- StreamingBasis: a basis read back in row blocks. Records selection and
  scaling as a recipe applied per block, so composing them reads nothing
- lift_basis: forms the ambient basis from the small right factor a
  decomposition already holds, writing it to a sink a block at a time.
  The one step in a snapshot decomposition that needs the ambient
  dimension, so the solvers supply only their own factor
- pivot_signs: the sign convention over row blocks, exact rather than
  approximate. Applied to the small factor rather than the basis, since
  a column scaling commutes through the lift

Proper orthogonal decomposition (``pod``)
-----------------------------------------
The fit shared by the random-field expansion and the reductions that
read the same basis.

- fit_snapshot_basis: center (or not), decompose in a metric, truncate
  by count or variance fraction, and apply the sample-covariance scaling
- SnapshotBasis: its result -- mean, basis, singular values and
  sample-covariance eigenvalues

Truncation (``truncation``)
---------------------------
How many modes of a spectrum to keep. Shared with the encoders, so a
variance fraction means the same thing at every entry point.

- by_count / by_variance_fraction / by_numerical_rank
- by_eigenvalue_floor: a caller-set floor, stricter than machine epsilon
- resolve_nterms: the exactly-one-of rule for the two caller-facing ones
"""
