# Changelog

All notable changes to PyApprox are documented in this file. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Entries are added under **Unreleased** as user-facing changes merge; the
section is renamed to the version number when a release is tagged (see
[docs/RELEASING.md](docs/RELEASING.md)).

## [Unreleased]

### Added

- `pyapprox.quadrature.compression.MomentCompressor(bkd, solver,
  selector=AllCandidates(bkd)).compress(points, weights, basis) ->
  ((points, weights), diagnostics)`: compresses a rule to about as many
  positive-weight nodes as the basis has functions, matching its moments
  by non-negative least squares (pass the degree-2N basis to keep
  degree-N Gram matrices). The solver (`pyapprox.linalg.nnls.ScipyNNLS`
  or `EarlyStoppingLawsonHanson`) and the candidate selector satisfy
  protocols the module owns, so `quadrature` imports neither `linalg` nor
  `polynomials`. `pyapprox.polynomials.leja.candidates.
  LejaSeededCandidates` proposes the rows a row-pivoted LU selects plus
  random rows, fewer candidates than every node.
- `pyapprox.quadrature.pushforward.pushforward(points, weights,
  transform) -> (points, weights)`: maps a reference rule's points by a
  transform (`CubatureTransformProtocol`, `map_from_canonical(samples)`)
  and keeps its probability weights, so the result integrates against
  the pushforward of the reference measure. No measure is declared or
  checked: a transform maps whatever points it is given, and pairing it
  with a suitable rule is the caller's.
  `pyapprox.quadrature.box_transform.BoxTransform` maps [-1, 1]^d onto a
  box. Integrate against another measure with `change_of_measure`.
- `pyapprox.quadrature.change_of_measure.change_of_measure(points,
  weights, reference_log_density, transform, target) -> (points,
  weights)`: maps reference points by the transform and reweights their
  probability weights by w = q(T(u)) |det DT(u)| / rho(u), so the
  result integrates against a target with a Lebesgue density
  (`TargetDensityProtocol.log_density`). The transform states
  `log_abs_det_jacobian` (`JacobianTransformProtocol`; `BoxTransform`
  does); the caller passes log rho at the points, shape (1, nsamples).
  `Lebesgue(bkd)` is the target for volume and area integrals.
- `pyapprox.surrogates.affine.expansions.fitters.LeastInterpolationFitter`
  and `LeastInterpolant`: least orthogonal interpolation of data at given
  points (Narayan and Xiu). The interpolant lies in the lowest-degree
  space the points determine, so the expansion's basis may be larger than
  the number of points. `LeastInterpolationFitter(bkd, blocking,
  weighting=None).fit(expansion, samples, values)` factors all points at
  once and returns a `DirectSolverResult`; `LeastInterpolant(expansion,
  blocking)` grows by `add_samples(samples, values)` (nodes inserted
  without refactoring later blocks) and `extend_basis(expansion)` (one
  new column block), and `surrogate()` returns the interpolant. The
  blocking (e.g. `TotalDegreeBlocking(basis)`) is the only choice of
  variant; row weights do not change the interpolant. Both raise
  `ValueError` when the basis cannot interpolate at every point.
- `pyapprox.polynomials.leja.interpolation_system.PivotedInterpolationSystem`:
  the weighted points-by-basis matrix and its `BlockPivotedLU` as an
  immutable value. `selected(n)`, `with_candidates`, `with_nodes`,
  `with_basis` (new functions as one column block) and `with_weighting`
  each return a new system, weights recomputed on every row and applied
  by rescaling; `coefficients(values)` solves for the interpolant at the
  pivots and `quadrature_weights(moments)` gives the interpolatory
  quadrature weights there (two triangular solves). Column blockings: `TotalDegreeBlocking(basis)`,
  `FixedBlocking(widths)`, `SingleColumnBlocking()`.
  `BlockPivotedLU.copy()` returns an independent factorization sharing
  its arrays.
- `BlockPivotedLU(..., block_widths=, pivot_rule=RankRevealingQR(bkd))`
  (`pyapprox.linalg.pivoted_lu`): pivots chosen per column block by a
  column-pivoted QR of the transposed block, in backend operations, the
  factorization of least orthogonal interpolation. A rank-deficient block
  keeps its numerical rank and the next block continues; `rotation()`
  returns the block-diagonal `H` with `matrix[pivots] @ H.T == L @ U`.
  One-column blocks give partial pivoting's points. `update` may stop
  inside a block and resume it after `add_rows`, `rescale_rows` or
  `add_columns(new_block=False)` (columns appended to the last block)
  with the rows already chosen kept first. `insert_pivot_rows(rows)` adds
  interpolation nodes that must become pivots: each joins the first block
  with a free direction where its residual does not vanish, without
  refactoring later blocks (`add_rows` still adds candidates); at the
  first row no block takes, it stops as `update` does, `success()`
  False and that row and the rest kept as candidates.
  `PartialPivoting` now also factors a panel holding both forced and free
  rows.
- `pyapprox.surrogates.affine.marginal_quadrature.cubature_for_marginals
  (marginals, npoints_1d, bkd) -> (points, weights)`: the tensor product
  of each marginal's orthonormal-polynomial Gauss rule mapped onto the
  marginal's domain, with probability weights, so
  `quadrature_sum(f(points), weights, bkd)` is E[f(X)].
- A `pairing` argument, satisfying
  `pyapprox.surrogates.affine.marginal_bases.MarginalPairingProtocol`
  (`pair(marginal, bkd) -> MarginalPolynomial`), on `create_basis_1d`,
  `create_bases_1d`, `transform_for_marginal`,
  `gauss_rule_for_marginal`, `cubature_for_marginals`,
  `marginal_subset_rules` and `create_pce_from_marginals`, and on the
  sparse-grid `GaussLagrangeFactory`, `LejaLagrangeFactory`,
  `ClenshawCurtisLagrangeFactory` and `canonical_leja_sequence`. It chooses the
  polynomial and map for each marginal; the default, `DefaultPairing`,
  is the library's choice (`polynomial_for_marginal`), so omitting it
  changes nothing.
- `pyapprox.quadrature.TensorProductRule(factors, bkd)`: the tensor
  product of 1-D rules given as (points (1, n), weights (n,)) pairs,
  points varying fastest in the last variable.
- Backend methods `ndtri` (standard normal quantile, accurate in the
  tails), `xlogy` (`x log y` with `0 log 0 = 0`) and `stop_gradient`
  (the value with no derivative: `v + (s - stop_gradient(s))` attaches
  the derivatives of `s` to a value `v` computed elsewhere), on the
  NumPy, torch and JAX backends. torch does not implement `ndtri` on
  MPS.
- Backend method `erfc` (complementary error function, accurate where
  it is small) on the NumPy, torch and JAX backends. torch does not
  implement it on MPS.
- Backend method `host_call(fn, *arrays)`: an elementwise NumPy function
  (a ufunc such as `scipy.special.gammaincinv`, or a module-level
  function) evaluated on the host, its result a constant with no
  derivative. Compiled and batched code keeps it: on torch a custom
  operator per function (no graph break under
  `torch.compile(fullgraph=True)`, batched under `torch.func.vmap`), on
  JAX `jax.pure_callback` (under `jit`, `grad` and `vmap`).
- 3D linear elasticity and hyperelasticity in the Galerkin module
  (hex/tet, degree 1–2): Newton solves via a new analytical neo-Hookean
  tangent, 3D manufactured solutions, component-wise Dirichlet BCs
  (symmetry/roller conditions), and 3D Neumann/Robin traction support.
- Dimension-generic elasticity post-processing (`strain_from_displacement`,
  `stress_from_strain`, `von_mises_stress`, `integrate`) with an explicit
  plane-stress/plane-strain/3d assumption, replacing the 2D-only `*_2d`
  functions.
- `LatinHypercubeSampler` in `pyapprox.quadrature.sampling`: Latin hypercube
  designs via `scipy.stats.qmc` with optional scrambling, strength-2
  (orthogonal-array) designs, discrepancy optimization, and inverse-CDF
  transformation. Designs are not extensible, so `sample()` is
  single-shot per design (call `reset()` for a new design).
- `TruncatedPivotedQRFactorizer` in `pyapprox.linalg`: matrix-free
  truncated column-pivoted QR (Householder with Businger–Golub pivoting)
  that matches scipy's `geqp3` pivot order but runs only `npivots`
  reflector steps; NumPy and Torch backends plus an optional Numba fast
  path.
- `RidgeCVFitter` in `pyapprox.surrogates.affine.expansions.fitters`:
  ridge regression selecting the regularization strength via fast
  leave-one-out / leave-many-out cross-validation (hat-matrix formula,
  no per-fold refitting).
- `Backend.cond`: backend-generic matrix condition number (NumPy and
  Torch), with `ord` typed like `norm`.
- `PCAFunctionEncoder.fit_from_data` accepts `center=False` for
  uncentered POD.
- `RandomizedSVD` accepts an optional `seed` drawn from a local
  `RandomState` (reproducible without perturbing the global NumPy RNG).
- `AdvectionDiffusionReaction` (Galerkin) exposes `stiffness_forms()`,
  `forcing_form()`, `reaction_form()`, and `reaction_jacobian_form()` so
  consumers (e.g. hyper-reduction) can assemble the weak form on
  element-restricted bases.
- `PeriodicStructuredMesh1D` in `pyapprox.pde.galerkin.mesh`: 1D Galerkin
  mesh with endpoint-identified (periodic) topology; requires the `fem`
  extra.
- Operator-inference PDE problems in `pyapprox_benchmarks.problems.pde`:
  periodic viscous Burgers and homogeneous Chafee–Infante.
- `GalerkinModel` accepts `method="implicit_midpoint"` for transient
  solves.
- `pyapprox-benchmarks` now ships a `py.typed` marker so downstream mypy
  checks its types instead of resolving imports as `Any`.
- Parameterized PDE forward models with adjoint gradients and
  Hessian-vector products across both the Galerkin and collocation
  solvers: physics expose typed coefficient-sensitivity assemblies,
  parameterizations share one chain-rule engine (composites reject
  overlapping coefficients), and steady/transient models select their
  derivative capability at construction. Third-party solver contract in
  `docs/conventions/pde_solver_extension.md`.
- 3D collocation linear elasticity at full parity with 2D, including
  Lamé-field sensitivities, boundary tractions, and domain-decomposition
  interface fluxes.
- Sparse grid moments classes: `QuadratureMoments` (the sparse-grid rule
  applied to `f^2`), `PCEMoments` (exact, globally polynomial bases only)
  and `CrossMomentMoments` (exact for any basis, including piecewise).
  They report different quantities; each docstring says which.
- `QuadratureVarianceIndicator` refines on the variance
  `QuadratureMoments` defines, as an alternative to
  `SummedSubspaceVarianceIndicator`.
- `PCEVarianceIndicator` refines on `Var[I_K f]`, the variance
  `PCEMoments` defines. Globally polynomial bases only.
- `HierarchicalMoments` for the mean of a hierarchical surrogate.
- Batch derivatives (`jacobian_batch`, `hessian_batch`, `hvp_batch`,
  `whvp_batch`) on `TensorProductInterpolant`, and hence on sparse grid
  subspaces and `CombinationSurrogate`. Each evaluates every point in one
  contraction rather than looping, and is declared exactly when its
  single-sample counterpart is.
- `ChunkedVectorizedLogLikelihood` in `pyapprox.probability.likelihood`:
  evaluates any vectorized log-likelihood over chunks of observation
  samples through an injected mapper (any `pyapprox.evaluation.parallel`
  backend, e.g. `SequentialBackend` or `FuturesBackend`).
- `sf(samples)`, the survival function `1 - cdf` computed directly, on
  `GammaMarginal` (`Q(k, x)`), `BetaMarginal`, `GaussianMarginal`,
  `UniformMarginal`, `SASNormalMarginal` and `ScipyContinuousMarginal`.
  It keeps its relative accuracy where `cdf` rounds to 1 (Gamma(2) at
  x = 700: 6.9e-302), and is differentiable as `cdf` is.
- `isf(survival)`, the inverse survival function, on the same six
  marginals: the `x` with `sf(x) = q`, accurate where `q` is far below
  machine epsilon and `invcdf(1 - q)` would give `inf`. Gamma and Beta
  take SciPy's `gammainccinv`/`betainccinv` as a constant and attach the
  exact first and second derivatives in `q` and the shapes with one
  Halley step, as `invcdf` does; `dx/dq = -1/pdf`. The backing functions
  are `inverse_regularized_upper_gamma` and
  `inverse_regularized_incomplete_beta_complement`.

### Changed

- **Breaking: `ClenshawCurtisQuadratureRule` moved to
  `pyapprox.quadrature.clenshaw_curtis` and lost `prob_measure`.** Import
  it from there or from `pyapprox.quadrature`; the old path
  `pyapprox.polynomials.univariate.globalpoly(.quadrature)` no longer
  exports it (no alias: `polynomials` and `quadrature` do not import each
  other). Its weights are always probability weights, summing to 1; for
  the Lebesgue measure on [-1, 1] multiply them by 2, which is what
  `prob_measure=False` did.
- **Breaking: `GaussianTransform` and `IndependentGaussianTransform`
  take marginals with `sf` and `isf`.** They declare
  `GaussianTransformMarginalProtocol` (`nvars`, `cdf`, `sf`, `invcdf`,
  `isf`, `logpdf`) and raise `TypeError` for a marginal without them;
  every continuous marginal in `pyapprox.probability.univariate` has
  both.
- **Breaking: `GumbelCopula` stores `theta` itself.** Its
  hyperparameter, formerly `log_theta_minus_1` (`theta = 1 + exp(s)`,
  `s` in [-50, 10], so `theta = 1` was stored as `1 + 9e-14`), is now
  `theta` with bounds [1, 100], and the constructor refuses `theta`
  above 100. `theta = 1` is exact independence, the corner u = (1, 1)
  included. Values set through `hyp_list()` are `theta`, not its log
  excess.
- **Breaking: `ClaytonCopula` stores `theta` itself, and Clayton and
  Frank accept `theta = 0`.** Clayton's hyperparameter was `log theta`
  with `theta` in [1e-6, 100]; it is now `theta` in [0, 100].
  `FrankCopula` refused `theta = 0` although its bounds (-50, 50)
  contained it, and every method gave 0/0 there; its constructor now
  takes [-50, 50] and refuses values outside. Both are the independence
  copula at `theta = 0`, exactly, and their methods are analytic
  through it (the `1/theta` terms are formed with `theta` factored out),
  so derivatives in `theta` there are the right ones and a fit started
  at independence moves off it.
- **Breaking: `CholeskyCorrelationParameterization` optimizes unit-row
  coordinates.** Its hyperparameter, formerly `chol_lower` (the strict
  lower elements of L in [-1, 1], with the diagonal
  `sqrt(max(1 - sum L_ij^2, 1e-15))`), is now `chol_lower_ratio`,
  `x_ij = L_ij / L_ii`, unbounded: row i of L is
  `(x_i1, ..., 1) / sqrt(1 + sum x_ij^2)`. Every parameter value is a
  correlation matrix; before, a row past `sum L_ij^2 = 1` gave a
  diagonal of 3e-8, a matrix whose diagonal exceeded 1, and a zero
  gradient. The constructor still takes the strict lower elements of L
  and now raises `ValueError` for a row whose squares sum to 1 or more.
  `log_det` is `-sum log1p(sum x_ij^2)`.
- **Breaking: `PivotedLUFactorizer` is renamed `BlockPivotedLU`** (in
  `pyapprox.linalg.pivoted_lu`), with the same arguments and results. It
  takes a new `pivot_rule=` (`BlockPivotRuleProtocol`) that chooses the
  row pivots of each panel; `PartialPivoting(bkd)`, the default, gives
  the earlier pivots, and `ForcedRows(bkd)` factors without pivoting.
  Replace the class name; it is also `LejaSampler`'s default
  `factorizer=`.
- **Breaking: OED sampling strategies are passed as objects, not
  names.** `create_kl_oed_objective` takes `outer_strategy=` and
  `inner_strategy=` (default `GaussStrategy()`) in place of
  `outer_sampler_type=` / `inner_sampler_type=` strings, and
  `OEDDataGenerator.setup_quadrature_data` takes `strategy` in place of
  `quadrature_type`. Replace `"gauss"`, `"mc"`, `"halton"`, `"sobol"`
  with `GaussStrategy()`, `MCStrategy()`, `HaltonStrategy()`,
  `SobolStrategy()` from `pyapprox.expdesign.quadrature`; a user-defined
  `SamplerStrategy` works without registration. A non-strategy raises
  `TypeError`. The module `pyapprox.expdesign.objective.factory` is
  renamed `pyapprox.expdesign.objective.kl_factory`; imports from
  `pyapprox.expdesign` and `pyapprox.expdesign.objective` are unchanged.
- **Breaking: `HaltonSampler`, `SobolSampler` and `LatinHypercubeSampler`
  return points on [0, 1]^d only.** Their `distribution=` and
  `transform_to_normal=` arguments are removed; map the points with
  `CubatureSequence(sampler, InverseCDFTransform(joint))`
  (`pyapprox.quadrature.pushforward`, `pyapprox.probability.transforms`),
  which gives the same points as `distribution=joint`. For
  `transform_to_normal=True` use a joint of `GaussianMarginal(0, 1)`;
  the old path clipped probabilities to [1e-10, 1 - 1e-10], the
  transform does not, so an unscrambled sequence from `start_index=0`
  maps its first point to -inf (use `start_index >= 1` or
  `scramble=True`). `start_index` and `scramble` are now the third and
  fourth positional parameters. The samplers satisfy
  `ReferenceSequenceProtocol` (`bkd`, `nvars`, `sample`, `reset`), which
  declares no measure; `CubatureSequence` has no `measure()` and takes
  one type parameter.
- **Breaking: `GammaMarginal` takes `max_shape` in place of
  `quadrature_rule` and `nquad_samples`.** Its CDF no longer integrates
  by quadrature (see Fixed); `max_shape` (default 100) is the largest
  shape the CDF computes to full accuracy and the shape
  hyperparameter's upper bound (it was 1e10), and a larger shape at
  construction raises `ValueError`. The CDF's cost grows like
  `sqrt(max_shape)`. For speed without derivatives, use
  `ScipyContinuousMarginal(scipy.stats.gamma(...), bkd)`.
- **Breaking: `BetaMarginal` takes `max_shape` in place of
  `quadrature_rule` and `nquad_samples`**, and
  `ScipyGaussLegendreQuadrature01` is removed (it served only that
  argument). `max_shape` (default 1000) bounds both shapes as in
  `GammaMarginal`; the CDF's cost grows slowly with it (128 iterations
  at 1000). For speed without derivatives, use
  `ScipyContinuousMarginal(scipy.stats.beta(...), bkd)`.
- **Breaking: `ConditionalBeta` takes `max_shape` (default 1000) in
  place of `nquad_samples`**: its `reparameterize` no longer integrates
  by quadrature (see Fixed). `max_shape` bounds the shapes the quantile
  computes to full accuracy; the shapes come from the parameter
  functions, so a larger one is not refused but gives inaccurate
  samples.
- **Breaking: `BetaMarginal.alpha()`/`.beta()` and
  `GammaMarginal.shape()`/`.scale()`/`.rate()` return arrays of shape
  `(1,)` instead of Python floats**, so derivatives with respect to the
  hyperparameters flow through them. Callers that need a float convert
  with `bkd.to_float(...)`.
- **Breaking: `FunctionMarginalizer` takes rule providers.**
  `FunctionMarginalizer(function, rule_provider)` no longer takes `bkd`
  (it uses the function's) and takes a `SubsetRuleProviderProtocol` in
  place of `QuadratureFactoryProtocol`: for any subset of variables it
  returns an integrator with `integrate(func)` (`IntegratorProtocol`), so
  a fixed rule and an adaptive integrator are both passed in configured.
  What the rules integrate against is fixed by how the provider was
  built. Providers: `quadrature.subset_rules.TensorProductSubsetRules
  (factors, bkd)` (product measures, from one 1-D rule per variable
  given as points `(1, n)` and weights `(n,)`); for marginal densities
  (replacing `TensorProductQuadratureFactory`), its factors are
  `polynomials.univariate.gauss_rule.lebesgue_gauss_legendre(lb, ub,
  npoints, bkd)`, Gauss-Legendre with weights summing to the interval's
  length; `surrogates.affine.marginal_quadrature.
  marginal_subset_rules(marginals, npoints_1d, bkd)` (replaces
  `ProbabilityMeasureQuadratureFactory`; for expectations), and
  `FixedSubsetRules(indices, rule, bkd)` (one rule for one subset, any
  measure, dependent ones included). `CopulaDistribution.plotter` takes
  `rule_provider=` in place of `quad_factory=`. Reduced functions now
  pickle.
- **Removed: `TensorProductQuadratureFactory` and
  `ProbabilityMeasureQuadratureFactory`.** Their weights meant Lebesgue
  or probability depending on which was picked; use the providers
  above.
- **Breaking: `StroudCdD2/3/5` integrate against the uniform probability
  measure on [-1, 1]^d.** Their weights sum to 1, so `integrate` returns
  the mean of the integrand over the cube; it used to return the
  Lebesgue integral, with weights summing to 2^d. Multiply by `2**nvars`
  for the old value. Map a rule onto any box with
  `pushforward(*rule(), BoxTransform(domain, bkd))`.
- **Breaking: quadrature rules' `integrate(func)` follows the sample
  convention.** `func` returns values of shape `(nqoi, nsamples)`, as
  every `FunctionProtocol` does, and `integrate` returns `(nqoi, 1)`.
  It used to expect `(nsamples, nqoi)` and return `(nqoi,)`; a
  `(nqoi, nsamples)` function then broadcast against the weights into a
  wrong result without an error. A value array of the wrong shape now
  raises `ValueError`. Applies to `StroudCdD2/3/5`,
  `TensorProductQuadratureRule` and its parameterized form, the affine
  `TensorProductQuadratureRule` and `FixedTensorProductQuadratureRule`,
  `ParameterizedIsotropicSparseGridQuadratureRule`, and the rules from
  `TensorProductQuadratureFactory`. Transpose the values your function
  returns. Rule weights keep their shape.
- **Breaking: `InducedSampler(basis, bkd, nquad)` no longer takes `rho`.**
  The basis already carries the reference measure through its univariate
  Gauss rules, and the argument was never read; drop it from calls. The
  `rho()` accessor is gone with it. `MonteCarloSampler` and the
  numeric orthonormal polynomials now accept any object with the methods
  they use (`rvs`; `pdf`, `is_bounded`, `interval`), not only
  `pyapprox.probability` distributions.
- **Breaking: pairing marginals with polynomials moved to
  `pyapprox.surrogates.affine.marginal_bases`.** `create_basis_1d` and
  `create_bases_1d` are no longer re-exported from
  `pyapprox.polynomials.univariate`, and `get_transform_from_marginal`
  no longer from there either (it becomes `transform_for_marginal`);
  import them from `pyapprox.surrogates.affine.marginal_bases`. Their
  old module (`factory` in that package) still resolves, with a
  deprecation warning. New in that module:
  `exact_polynomial_for_marginal`, `polynomial_for_marginal` and the
  `MarginalPolynomial` pair (polynomial, affine map or None). Callers
  who know the family can instead build the basis directly, e.g.
  `TransformedBasis1D(LegendrePolynomial1D(bkd), transform)`.
  `get_transform_from_marginal` is no longer re-exported from
  `pyapprox.surrogates.sparsegrids` or its `basis_factory` either, and
  `pyapprox.surrogates.affine.expansions.pce.get_basis_from_marginal`,
  a wrapper of `create_basis_1d`, is removed: call `create_basis_1d`.
  Module `pyapprox.polynomials.univariate.registry` is deleted with all
  its names (`ANALYTICAL_MARGINAL_REGISTRY`, `DISCRETE_MARGINAL_REGISTRY`,
  `register_analytical_marginal`, `register_discrete_marginal`,
  `get_transform_from_marginal`); the pairing is
  `exact_polynomial_for_marginal` / `polynomial_for_marginal`, and a
  family it does not cover is injected as a basis, not registered.
  Importing `pyapprox.polynomials` or `pyapprox.quadrature` no longer
  loads `pyapprox.probability`.
- **Breaking: `pyapprox.quadrature` no longer takes marginals.**
  `gauss_quadrature_rule(marginal, npoints, bkd)` is now
  `gauss_rule_for_marginal` and, with `ProbabilityMeasureQuadratureFactory`,
  lives in `pyapprox.surrogates.affine.marginal_quadrature` (the old
  factory module path still resolves, with a deprecation warning).
  A Gauss rule on an affine image of a polynomial's domain, with no
  distribution object, is the basis's own:
  `TransformedBasis1D(polynomial, transform).gauss_quadrature_rule(n)`
  after `set_nterms(n)`.
- **Breaking: `OrthonormalPolynomial1D` is one concrete class taking a
  recurrence.** `OrthonormalPolynomial1D(recurrence)` accepts any object
  satisfying `RecurrenceProtocol` (`bkd()`, `extend(ab, nterms)`,
  `max_nterms()`), so a new family is a recurrence passed in, not a
  subclass. `max_nterms()` is the number of terms the measure supports,
  `None` when unbounded (Krawtchouk `n_trials + 1`, Hahn `N + 1`,
  discrete Chebyshev `N`, Stieltjes the number of masses);
  `polynomial.max_nterms()` returns it, and `set_nterms` past it raises
  `ValueError`, as does a Gauss rule or Leja sequence asking for more
  points. A Leja sequence on a finite discrete measure can now hold
  every support point. Removed: `operates_in_physical_domain()`; every
  polynomial lives on its recurrence's domain, and a map from the
  user's domain is paired with it (`TransformedBasis1D`,
  `NativeBasis1D` for the identity). New recurrence
  objects in `pyapprox.polynomials.univariate.globalpoly`:
  `JacobiRecurrence`, `HermiteRecurrence`, `LaguerreRecurrence`,
  `KrawtchoukRecurrence`, `HahnRecurrence`, `CharlierRecurrence`,
  `DiscreteChebyshevRecurrence`; `polynomial.recurrence()` returns the
  one in use. The named classes (`LegendrePolynomial1D`,
  `HermitePolynomial1D`, ...) keep their constructors. `set_nterms`
  now computes only the rows not yet held: lowering `nterms` keeps the
  computed rows, and raising it again computes nothing. The recurrence
  functions (`jacobi_recurrence`, ...) take `start` to compute only rows
  `start` onward. Removed: the parameter properties of the discrete and
  Laguerre classes (`n_trials`, `p`, `N`, `alpha`, `beta`, `mu`, `rho`)
  and setting `_prob_meas` on a polynomial; build
  `OrthonormalPolynomial1D(JacobiRecurrence(a, b, bkd, probability=False))`
  for the unnormalized Jacobi weight.
- **Breaking: recurrence parameters are arrays, and the recursion
  coefficients and Gauss rules are differentiable in them.** The
  recurrence objects and functions take real parameters as 0-d backend
  arrays (Jacobi `alpha`, `beta`; Hermite and Laguerre `rho`;
  Krawtchouk `p`; Hahn `alpha`, `beta`; Charlier `mu`), e.g.
  `JacobiRecurrence(bkd.asarray(1.0), bkd.asarray(2.0), bkd)` or
  `hahn_recurrence(n, N, bkd.asarray(a), bkd.asarray(b), bkd)`;
  integer parameters stay `int`. The named classes still take floats.
  Out-of-range parameters now raise at construction, including Jacobi
  `alpha`, `beta <= -1` and Hermite `rho <= -1/2`.
- **Breaking: one continuous numeric polynomial, on its measure's own
  domain, with an injected integrator.**
  `BoundedContinuousNumericOrthonormalPolynomial1D` and
  `UnboundedContinuousNumericOrthonormalPolynomial1D` are replaced by
  `ContinuousNumericOrthonormalPolynomial1D(measure, bkd,
  nquad_points=100, integrator=None)`. The polynomial no longer maps a
  marginal onto [-1, 1] itself: pass the marginal's canonical image,
  `AffineImageMeasure(marginal, transform)`, and map samples with the
  same transform; passing a raw marginal now gives polynomials of the
  marginal on its own domain. `polynomial_for_marginal` (in
  `pyapprox.surrogates.affine.marginal_bases`) does both from one
  transform, `canonical_transform(measure, bkd)` by default (bounded
  support onto [-1, 1]; an unbounded measure centered on its median
  interval and scaled by its central 68.27% half-width), or the one
  passed as `transform=`; the pair it returns carries that transform.
  Unbounded custom marginals are now paired on this canonical domain.
  `IntegratorProtocol` is stateless, `integrate(integrand, lower, upper)
  -> float`; `GaussLegendreIntegrator(bkd, npoints)` and
  `UnboundedIntegrator` implement it, and the latter marches over
  doubling tail intervals and raises `NonConvergentIntegralError`
  instead of returning a partial sum (a measure with too few finite
  moments for the requested terms now raises). `PredictorCorrector` and
  the `integrator_options` argument are removed;
  `PredictorCorrectorRecurrence(measure, integrator, bkd)` and
  `StieltjesRecurrence(samples, weights, bkd)` extend the rows already
  held instead of recomputing them. `lanczos_recursion` is renamed
  `stieltjes_recursion` (it is the discretized Stieltjes procedure).
- **Breaking: `pyapprox.polynomials.univariate`,
  `pyapprox.polynomials.univariate.globalpoly` and
  `pyapprox.surrogates.affine` no longer re-export functions.** Import
  the recurrence functions (`jacobi_recurrence`, ...),
  `evaluate_orthonormal_polynomial_1d`,
  `evaluate_orthonormal_polynomial_derivatives_1d`,
  `convert_orthonormal_to_monomials_1d` and the
  `univariate_lagrange_*` functions from their modules.
- **Breaking: Gauss-Lobatto weights now sum to the polynomial's own
  mass,** as its Gauss weights do: 1 for the probability-normalized
  Jacobi family (`JacobiPolynomial1D`, `LegendrePolynomial1D`, ... and
  `GaussLobattoQuadratureRule`), where they previously integrated the
  unnormalized weight `(1-x)^alpha (1+x)^beta` (sum 2 for Legendre).
  Nodes are unchanged. New in
  `pyapprox.polynomials.univariate.globalpoly.orthopoly_base`:
  `gauss_lobatto_rule(rcoefs, npoints, lower, upper, bkd)`, a Lobatto
  rule for any measure from its recursion rows (Golub's method), so
  numeric polynomials and recurrences built from array parameters have
  one too and it is differentiable in the rows; and
  `gauss_quadrature_from_recurrence(rcoefs, npoints, bkd)`.
- Importing `pyapprox.polynomials.univariate` no longer loads
  `scipy.special`, the NumPy backend or `scipy.sparse.linalg` (about
  120 ms after NumPy and SciPy, plus about 260 ms for `scipy.special`
  when cold).
- Discrete marginals now get closed-form families where they exist:
  SciPy binomial -> Krawtchouk, beta-binomial and hypergeometric (full
  support) -> Hahn, `DiscreteChebyshevMarginal` -> discrete Chebyshev,
  instead of the Stieltjes procedure on the masses (equal to rounding).
  A SciPy discrete marginal with a nonzero `loc` gets its family on
  {0, 1, ...} with the shift `x = loc + t`
  (`UnboundedAffineTransform1D(bkd, loc, 1.0)`) as the pair's transform;
  a shifted Poisson previously got a Charlier polynomial that ignored
  the shift. A bounded
  `ScipyContinuousMarginal` now gets a basis instead of raising
  `AttributeError` (no `bounds()`); its map comes from `interval(1.0)`.
  A SciPy discrete marginal with infinite support and no closed form
  (negative binomial, geometric, logser, ...) gets
  `LatticeStieltjesRecurrence` (new, in
  `pyapprox.polynomials.univariate.globalpoly.numeric`, with
  `DiscreteLatticeMeasureProtocol` and `NonConvergentRecurrenceError`):
  the Stieltjes procedure on a window of the support grown until the
  rows requested stop changing, instead of one fixed cut at the 1e-12
  quantiles, which left rows off by about 1e-6. A tail that decays
  only algebraically (Zipf) raises `NonConvergentRecurrenceError`.
- **Breaking: `ScipyDiscreteMarginal.probability_masses()` raises
  `ValueError` on an infinite support** instead of returning a list
  truncated at the 1e-12 quantiles.
- `SASNormalMarginal.interval(alpha)` is new, so a SAS-normal marginal
  gets a numeric polynomial basis (it raised `ValueError` before).
- **Breaking: fewer package re-exports.** Package `__init__` files now
  re-export only their own light names, so importing them no longer
  loads SciPy, local OED or the analytical benchmarks. Import the
  following from their modules instead:
  - from `pyapprox.expdesign`: the sample statistics
    (`SampleAverageMean`, `SampleAverageVariance`, `SampleAverageStdev`,
    `SampleAverageEntropicRisk`, `SampleAverageSmoothedAVaR`,
    `SampleStatistic`) from `pyapprox.risk.<module>`; `HaltonSampler`
    and `SobolSampler` from `pyapprox.quadrature.sampling.halton` /
    `.sobol`; local OED criteria, design matrices and solvers from
    `pyapprox.expdesign.local.<subpackage>.<module>`; the
    conjugate-Gaussian benchmarks from `pyapprox.expdesign.analytical.*`.
  - from `pyapprox.surrogates.gaussianprocess.fitters`:
    `DGPMaximumLikelihoodFitter` and `MFDGPSequentialFitter` from
    `.deep_gp_fitter`, `ExactNARGPFitter` and `ExactNARGPFitResult` from
    `.nargp_fitter` (they take networkx graphs; importing the GP package
    no longer loads networkx).
  - from `pyapprox.sensitivity`: the `plot_*` functions from
    `pyapprox.sensitivity.plots`; from `pyapprox.surrogates.sparsegrids`:
    `plot_sparse_grid_points` from `.plot` (neither package import loads
    matplotlib now).
  - from `pyapprox.multiindex`: `plot_indices_2d`, `plot_indices_3d`,
    `format_index_axes` and `plot_index_sets` from
    `pyapprox.multiindex.plot` (importing `pyapprox.multiindex` no longer
    loads matplotlib).
  - from `pyapprox.kernels.multioutput`: `DAGMultiOutputKernel` from
    `.dag_kernel` and `MultiLevelKernel` from `.multilevel` (also no
    longer re-exported by `pyapprox.kernels`); both use networkx, which
    importing `pyapprox.kernels` no longer loads.
  - from `pyapprox.probability` and `pyapprox.probability.univariate`:
    `ScipyContinuousMarginal` from
    `pyapprox.probability.univariate.scipy_continuous`,
    `ScipyDiscreteMarginal` from
    `pyapprox.probability.univariate.scipy_discrete`.
- **Breaking: optimizers are injected, not configured by flags.**
  `EntropicFitter`, `FSDFitter`, `SSDFitter`, `AVaROptimizer`,
  `MinimaxOptimizer`, `LocalOEDSolver`, `MinimaxLocalOEDSolver`
  and `AVaRLocalOEDSolver` take `optimizer=` (a stateless optimizer,
  e.g. `ScipyTrustConstr(BackendCoordinates(bkd), maxiter=..., gtol=...)`)
  in place of `verbosity`, `maxiter` and `gtol`; their defaults are
  unchanged. `RelaxedOEDSolver`, `RelaxedKLOEDSolver`, `solve_kl_oed`
  and `solve_prediction_oed` likewise take `optimizer=`, and
  `RelaxedOEDConfig` keeps only `weight_floor` (`verbosity`, `maxiter`,
  `gtol` and `xtol` removed). The function-train `MSEFitter` takes
  `optimizer=` in its constructor in place of `set_optimizer`, and
  `MSEFitterResult.optimizer_result()` is the optimizer's own result
  (`nit()` in place of `get_raw_result().nit`).
- **Breaking: removed the stateful optimizers** (`bind(...).minimize(x0)`):
  `ScipySLSQPOptimizer`, `ScipyTrustConstrOptimizer`, `LBFGSBOptimizer`,
  `ScipyDirectOptimizer`, `ScipyDifferentialEvolutionOptimizer`,
  `AdamOptimizer`, `TorchAdamOptimizer`, `ChainedOptimizer`,
  `MultiStartOptimizer`, `ROLOptimizer`, their results
  (`ScipyOptimizerResultWrapper`, `ROLOptimizerResult`),
  `BindableOptimizerProtocol`, `validate_objective` and the
  `validate_*constraint*` functions. Use the stateless optimizers, which
  minimize a `Formulation(BackendObjective(objective), bounds,
  constraints)` from an `Iterate(x0)`: `ScipySLSQP`, `ScipyTrustConstr`,
  `ScipyLBFGSB`, `ScipyDirect`, `ScipyDifferentialEvolution` (each taking
  `BackendCoordinates(bkd)`), `BackendAdam`, `Chained`, `MultiStart` and
  `BackendRolSolver`. `AcquisitionOptimizer` requires its optimizer.
- **Breaking: `BayesianOptimizer` and `BayesianOptimizer.from_state`
  require `refit_fitter=`**, the fitter used on the steps the
  hyperparameter schedule does not re-optimize (a `RefitFitterProtocol`:
  `fit` and `set_prev_surrogate`); pass `GPIncrementalFitterAdapter(bkd)`
  for the previous built-in behavior, or `GPFixedFitterAdapter(bkd)`.
- **Breaking: removed** `pyapprox.surrogates.affine.solvers` and the
  solver re-exports from `pyapprox.surrogates.affine` (import the solvers
  from `pyapprox.optimization.linear`), `pyapprox.surrogates.basis`
  (import the piecewise polynomials from
  `pyapprox.polynomials.univariate.piecewisepoly`), and the empty
  `pyapprox.probability.marginalization`.
- **Breaking: removed** `create_basis_factories`,
  `create_bases_from_marginals`, `register_basis_factory` and
  `get_registered_basis_types` (`pyapprox.surrogates.sparsegrids`). Build
  the factories directly, one per dimension:
  `[GaussLagrangeFactory(m, bkd) for m in marginals]`,
  `LejaLagrangeFactory`, `ClenshawCurtisLagrangeFactory`, or
  `PiecewiseFactory(m, bkd, PiecewiseLinear)`. Leja weightings are passed
  as objects (`ChristoffelWeighting(bkd)`), not by name. A Leja factory
  builds its own canonical sequence unless given one: to compute one
  sequence for marginals related by an affine map (e.g. U[0,1] and
  U[-5,3], or any two Gaussians), build it with
  `canonical_leja_sequence(marginal, bkd, ...)` (in
  `pyapprox.surrogates.sparsegrids.basis_factory`) and pass it as
  `sequence=` to each factory; the weighting, objective, optimizer and
  `eps` then belong to that sequence.
- **Breaking: `FunctionTrain` input derivatives come from `derivatives()`.**
  `jacobian` and `jacobian_batch` are no longer public methods: read
  `ft.derivatives().jacobian`, `.jacobian_batch` or `.jvp`, which are None
  when an expansion has no input Jacobian.
- **Breaking: removed** `pyapprox.expdesign.local.adjoint` (`AdjointModel`,
  `LinearResidual`, `QuadraticFunctional`) and `M1inv` from the local OED
  design matrices. The A-, C-, I-, G- and R-optimal criteria solve the
  design state equation through the steady implicit-function engine, and
  `M1(w)` no longer caches an inverse.
- **Breaking: renamed** `ScipyLocalOEDSolver` to `LocalOEDSolver`, in
  `pyapprox.expdesign.local.solver.scalar_solver` (was `.scipy_solver`):
  it poses the scalar-criterion design problem and runs whichever
  optimizer is injected.
- **Breaking: removed** `pyapprox.expdesign.local.create_solver`,
  `create_criterion` and `create_design_matrices`; construct the design
  matrices, criterion and solver directly.
  (`create_design_matrices("quantile")` always raised `TypeError`.)
- `TorchBkd` no longer sets torch's global default dtype. Code that
  builds tensors with raw torch calls (`torch.tensor(1.0)`,
  `torch.zeros(n)`) gets torch's own default, float32, again; build
  arrays through the backend (`bkd.asarray`, `bkd.zeros`) or pass
  `dtype=bkd.real_dtype()`.
- The experimental `JaxBkd` takes `precision=` and `device=` like the
  other backends and no longer enables `jax_enable_x64` itself: double
  precision (the default) requires the caller to set it
  (`jax.config.update("jax_enable_x64", True)`) and raises otherwise;
  single precision runs either way.
- `TorchBkd.asarray` without a `dtype` coerces Python data by kind, as
  `NumpyBkd` does: ints become the index dtype (int64), bools stay
  bool, complex numbers the complex dtype; an existing array keeps its
  dtype. It used to turn all of these into the real floating dtype.
- Integer true division (`a / b` with both operands integer) has an
  undefined result dtype across backends: convert to a floating dtype
  first.
- Derivative access goes through a `Derivatives` bundle: functions
  declare jacobian/hessian/hvp capabilities via `derivatives()` instead
  of duck-typed methods. The legacy capability-tier protocols, the
  parameterized adapter package, and the `as_derivatives` shim were
  removed; `DerivativeChecker` requires the bundle.
- Randomized SVD classes renamed for accuracy (no aliases kept):
  `SinglePassRandomizedSVD` → `TwoPassRandomizedSVD` and
  `DoublePassRandomizedSVD` → `SymmetricRandomizedSVD`.
- `VarianceChangeIndicator` → `SummedSubspaceVarianceIndicator`
  (breaking, no alias). It sums each subspace's own variance, which is
  neither variance the moments classes report, and the old name implied
  otherwise.
- Sparse grid moments moved off the surrogates and subspaces (breaking,
  no aliases): `CombinationSurrogate.mean()` →
  `QuadratureMoments(s).mean()`, `HierarchicalSurrogate.mean()` →
  `HierarchicalMoments(s).mean()`,
  `TensorProductSubspace.integrate()` → `subspace_mean(subspace)`, and
  `TensorProductSubspace.variance()` → `subspace_variance(subspace)`.
  `CombinationSurrogate.variance()` has no drop-in replacement: it
  computed the summed per-subspace variance, now internal to
  `SummedSubspaceVarianceIndicator`, so use `PCEMoments` or
  `CrossMomentMoments` for the surrogate's variance and
  `QuadratureMoments` for the rule's.
- Error indicators take `(candidate, grid)` and return an error; queue
  order comes from an injected `PriorityProtocol`, defaulting to error
  per unit cost. `CandidateInfo` → `Candidate`, which carries the
  candidate's backward box instead of two prebuilt surrogates.
  `smolyak_coefs_with_candidate` was removed with no replacement; use
  `IncrementalSmolyakCoefficients`.
- Sparse grid subspace values are write-once: a second `set_values()`
  raises, as does a second `fit()` on one fitter. `append_new_values`
  requires every outstanding sample in a single call.
- `SparseGridToPCEConverter` raises for a non-polynomial interpolation
  basis (piecewise linear or quadratic) instead of returning
  coefficients that do not describe the interpolant. Use
  `CrossMomentMoments` for the variance of a piecewise surrogate, or
  `QuadratureMoments` for the rule's.
- Adaptive sparse grid `result()` now defaults to
  `include_candidates=True`, so all evaluated candidate subspaces are
  included in the surrogate; it raises `RuntimeError` if a candidate
  lacks values. Sparse grid basis factories are now picklable (usable
  with joblib).
- `adjust_sign_svd` now requires the `bkd` argument (keyword-only); the
  implicit NumPy fallback was removed.
- `Backend.any_bool` / `Backend.all_bool` no longer accept a `keepdims`
  argument (it could not affect the scalar result and returned the wrong
  type on the NumPy backend when set).

### Fixed

- `GammaMarginal.cdf` was wrong for shapes below 1 (off by up to 0.24
  at shape 0.3, 1.9e-2 at 0.7) and its derivatives in the shape were
  wrong for every shape below 1 and at large `x` (off by up to 1.3): it
  integrated a singular integrand with a 50-point Gauss-Legendre rule.
  It is now the regularized incomplete gamma function computed in
  backend operations (series and continued fraction), equal to mpmath to
  1e-12 relative, with derivatives of every order in the sample and
  both parameters by autodiff (first in the shape to 1e-11, second to
  1e-8 of the first). For samples below about 1e-15 its derivative in
  the sample was NaN (an unused branch formed `log1p(-1)`); it is now
  the density.
- `GammaMarginal.invcdf` and `BetaMarginal.invcdf` returned values with
  no derivative on torch (`requires_grad=False`: the result was copied
  through NumPy), and took their upper tail from a CDF that rounds to 1
  there (off by up to 1e-4 relative at p = 1 - 1e-12). Each is now
  SciPy's quantile, evaluated as a constant through `bkd.host_call`,
  moved by one Halley step on the backend CDF: equal to mpmath to 1e-13
  relative for p from 1e-12 to 1 - 1e-12, with exact first derivatives
  in p and the parameters (to 1e-11) and second derivatives (to 1e-8 of
  the first). Above p = 1/2 the step uses the upper tail. A Beta
  quantile within 1e-8 of its upper end carries `1 - t` only to
  absolute rounding, so its derivatives there are off by about
  `eps / (1 - t)` relative.
- `ConditionalBeta.reparameterize` inverted a 50-point Gauss-Legendre
  CDF (off by up to 1.8e-2 for shapes below 1) with one Newton step and
  clipped to `[1e-8, 1 - 1e-8]`. It is now `BetaMarginal`'s quantile with
  per-sample shapes, exact to 1e-13 with exact first and second
  derivatives in the shape functions' parameters. Its `logpdf` takes the
  one-sided limits at `lb` and `ub` (`xlogy`) and forms `log B` without
  cancellation, as `BetaMarginal` does.
- `ConditionalGamma.logpdf` was NaN at `y = 0` where the shape is 1
  (`0 * log 0`); it now takes the one-sided limit there (`xlogy`),
  `-log(scale)`.
- `GaussianTransform` copied its values through NumPy (no derivative on
  torch), clipped `F(x)` to `[1e-15, 1 - 1e-15]` (so every `y` below
  -7.94 became -7.94) and added `1e-15` to its Jacobians' denominators.
  It now uses `bkd.ndtr` and `bkd.ndtri` and forms its Jacobians in
  logs, with nothing clipped: `F(x) = 0` maps to `-inf` and `F(x) = 1`
  to `+inf`. The lower tail is exact to rounding (`Phi(-20)` to 1e-13
  relative); the upper tail is still limited by `F(x)` rounding to 1
  near `y = 8.3`. The torch autodiff Jacobian of either map equals the
  returned Jacobian to 1e-12. `IndependentGaussianTransform` accepts any
  sequence of marginals.
- `BivariateGaussianCopula` and `GaussianCopula` clipped `u` to
  `[1e-10, 1 - 1e-10]` (zero derivative outside, values moved within
  1e-10 of the ends) and formed `Phi^{-1}(u)` as `sqrt(2) erfinv(2u - 1)`,
  which loses the lower tail and is `-inf` below about 1e-16. They now
  use `bkd.ndtri`/`bkd.ndtr` with nothing clipped (`logpdf` to 1e-12 at
  u = 1e-300 and 1 - 1e-12). At 0 or 1 `h_function` and `h_inverse`
  return their one-sided limits; `logpdf` returns the limit on an edge
  and, at a corner, where the density has no limit, the limit along
  the ray on which the infinite normal scores grow at equal rates. No
  NaN enters a gradient from a point at an end.
- `ClaytonCopula` clipped `u` (and its h-function outputs) to
  `[1e-10, 1 - 1e-10]` and floored `u1^-theta + u2^-theta - 1` at 1e-30;
  `u^-theta` overflowed for small `u` at large `theta`. It now works in
  `a = -theta log u` with `log1p`/`expm1` forms that neither overflow nor
  cancel, nothing clipped: `logpdf`, `h_function` and `h_inverse` agree
  with mpmath to 1e-11 for `theta` in {0.1, 2, 20} down to u = 1e-300.
  At u = 0 the methods return their one-sided limits (the density's
  corner (0, 0) takes the limit along the diagonal, `+inf`).
- `FrankCopula` clipped `u` and its h-function outputs to
  `[1e-10, 1 - 1e-10]`, floored the `h_inverse` argument at 1e-30, and
  divided by `(e^-theta - 1) + (e^-theta u1 - 1)(e^-theta u2 - 1)`,
  whose terms cancel at large positive `theta`: at `theta = 50` log c was
  5e-11 off at u = (0.3, 0.7) and `+inf` at (0.8, 0.9), where the
  denominator rounded to 0. It now uses a hyperbolic form of that
  denominator that never cancels, and an `h_inverse` that switches to a
  difference of logarithms of positive sums where `log1p` would cancel;
  nothing is clipped, and the density is finite at the ends, so no
  limits are needed. `logpdf`, `h_function`
  and `h_inverse` agree with references derived from the CDF to 1e-11
  for `theta` in {-50, -10, 0.5, 10, 50} down to u = 1e-300.
  `kendall_tau` was `1 - 4 (1 - D_1) / theta` with the Debye integrand
  `t / (e^t - 1 + 1e-30)`, which cancels for small `theta` (3e-6
  relative at 1e-3, meaningless at 1e-6); it is now
  `(4 / theta^2) int_0^theta ((t/2) coth(t/2) - 1) dt`, exact to
  1e-14 there.
- `GumbelCopula` clipped `u` and the h-function output to
  `[1e-10, 1 - 1e-10]` and inverted the h-function by 60 bisection steps
  on that interval, with no derivative in `v`, `u2` or `theta`: against
  references derived from the CDF, `logpdf` was off by up to 0.78
  relative and `h_function`/`h_inverse` by factors up to 1e294 in the
  tails. It now works in `x = -log u` and `log x` without overflow or
  rounding `a = A^(1/theta)` itself (to 1e-13 for `theta` from
  1 + 1e-6 to 50, down to u = 1e-300). `h_inverse` is closed form
  through the Wright omega function: SciPy's `wrightomega` as a
  constant, moved by one Halley step in backend operations, so its
  first and second derivatives in `v`, `u2` and `theta` are exact. At
  u = 0 or 1 the methods return their one-sided limits; the density's
  corners (0, 0) and (1, 1) take the limit along the diagonal, `+inf`.
- `GaussianMarginal.cdf` was `0.5 (1 + erf(z / sqrt 2))`, which loses
  relative accuracy in the lower tail (2e-8 near z = -6) and is exactly
  0 below about z = -8.3; `invcdf` was `sqrt 2 erfinv(2p - 1)`, -inf
  for p below about 1e-16. They now use `bkd.ndtr` and `bkd.ndtri`:
  `Phi(-20)` to 1e-13 relative, and a copula distribution built on
  Gaussian marginals no longer sees `u = 0` in the lower tail.
- `GaussianTransform.map_to_canonical` lost the upper tail: `F(x)` rounds
  to 1 there, so every `y` above about 8.3 came out `+inf`. Above the
  median it now uses the survival function, `y = -Phi^{-1}(S(x))`, exact
  to 1e-13 out to y = 37 (Gamma(2) at x = 700). `map_from_canonical`,
  `x = F^{-1}(Phi(y))`, gave `inf` above y ≈ 8.3 for the same reason;
  above 0 it now uses the inverse survival function,
  `x = S^{-1}(Phi(-y))`, giving back x = 700 from y = 37.12 to 1e-13.
  `SASNormalMarginal`'s
  `cdf` and `invcdf` used `erf`/`erfinv` and lost the lower tail as
  `GaussianMarginal` did; they now use `bkd.ndtr`/`bkd.ndtri`.
- `BetaMarginal.cdf` was wrong for shapes below 1 (off by up to 1.8e-2
  for Beta(0.4, 0.6)), from the same quadrature. It is now the
  regularized incomplete beta function computed in backend operations
  (a continued fraction), equal to mpmath to 1e-12 relative for shapes
  up to 1000, with derivatives of every order in the sample and both
  shapes by autodiff (first to 1e-11, second to 1e-8 of the first).
  Its log-density constant `log B(alpha, beta)` is now formed without
  cancelling large `lgamma` values, which cost up to 4.4e-11 relative
  at shapes near 1000.
- `TorchBkd.ndtr` rounded the lower tail of the standard normal CDF to
  zero (0 at -10, where the value is 7.6e-24; 2% off at -8): it used
  `torch.special.ndtr`, which is `0.5 (1 + erf(x/√2))`. It is now
  `0.5 erfc(-x/√2)`, equal to SciPy to rounding. On MPS, which has no
  `erfc`, it keeps `torch.special.ndtr`.
- `GammaMarginal` and `BetaMarginal` at a support end returned NaN
  where the exponent there is zero (`GammaMarginal(1, 2).pdf(0)`, an
  exponential, was NaN instead of 0.5; `BetaMarginal(1, 3).pdf(0)` NaN
  instead of 3), and NaN for `pdf_jacobian` where the exponent exceeds
  1 (`0 * inf`), with a divide-by-zero warning at every end point.
  `pdf`, `logpdf`, `logpdf_jacobian`, `pdf_jacobian` and
  `logpdf_jacobian_wrt_params` now return their one-sided limits there.
- `ScipyDiscreteMarginal.interval(1.0)` returned SciPy's
  `interval(1)`, whose lower end is one below the support (`[-1, 5]`
  for a binomial with 5 trials); it now returns the support. Leja
  sequences of SciPy discrete marginals searched that wider interval.
- `hahn_recurrence` (and so `HahnPolynomial1D`) returned wrong
  recursion coefficients: the polynomials were not orthonormal under
  the beta-binomial or hypergeometric weight they document, and their
  Gauss rules had the wrong mean (5.6 instead of 2.4 for the
  beta-binomial (6, 2, 3)). It now uses the Hahn recurrence of Koekoek
  and Swarttouw and matches Lanczos on either weight to rounding.
- Leja sequences were placed outside the marginal's support whenever
  its domain differed from the polynomial's canonical one: a
  `UniformMarginal(0, 1)` produced points spanning only `[0.5, 1]` and
  a `UniformMarginal(2, 4)` produced `[5, 7]`. Any Leja sparse grid on
  such a marginal was built on the wrong points, and accuracy degraded
  sharply as levels rose. Symmetric marginals such as
  `UniformMarginal(-1, 1)` and `GaussianMarginal(0, 1)` were
  unaffected. Results on affected marginals will change, and improve.
- Surrogates and OED likelihood objects (Lagrange/tensor-product/sparse-grid
  interpolants, `MultiIndexBasis`, Gaussian OED likelihoods) could not be
  pickled, blocking multiprocess use
  ([#31](https://github.com/sandialabs/pyapprox/issues/31)).
- Nonlinear reaction Jacobian sign in the Galerkin
  advection–diffusion–reaction physics: `spatial_jacobian` was
  inconsistent with finite differences of `spatial_residual`, so Newton
  converged only linearly for nonlinear reactions.
- `ConstantSparseMassMatrix.as_matrix()` densified the sparse mass
  matrix, making Newton solves dense (~250× slower at 16k DOFs); it now
  stays sparse.
- `TorchBkd.prod` with `axis=None, keepdims=True` raised `RuntimeError`;
  it now matches NumPy semantics.

### Removed

- **Breaking:** `ParallelDiagonalGaussianLogLikelihood` (use
  `ChunkedVectorizedLogLikelihood(DiagonalGaussianLogLikelihood(...),
  mapper, nchunks)`), and the experimental
  `ParallelGaussianOEDInnerLoopLikelihood` and `ParallelKLOEDObjective`
  from `pyapprox.expdesign`.
- **Breaking:** module `pyapprox.surrogates.affine.basis.quadrature_rules`
  with its `QuadratureRule`, `TensorProductQuadratureRule` and
  `FixedTensorProductQuadratureRule`, and their re-exports from
  `pyapprox.surrogates.affine.basis` and `pyapprox.surrogates.affine`.
  For E[f(X)] under independent marginals use
  `pyapprox.surrogates.affine.marginal_quadrature.cubature_for_marginals`;
  for canonical-domain rules, `pyapprox.quadrature.TensorProductRule`
  over 1-D (points, weights) pairs; stored points and weights need no
  class.
- **Breaking:** `pyapprox.quadrature.TensorProductQuadratureRule`, a
  tensor product of 1-D rules that declared no measure. For E[f(X)]
  under independent marginals use `cubature_for_marginals(marginals,
  npoints_1d, bkd)` (the same points and weights as the tensor of
  `gauss_rule_for_marginal` rules); for canonical-domain rules,
  `TensorProductRule(factors, bkd)` over 1-D (points, weights) pairs.
  `ParameterizedTensorProductQuadratureRule`
  stays, with the same API.
- **Breaking:** `register_sampler`, `get_sampler` and `list_samplers`
  from `pyapprox.expdesign.quadrature` (the name registry of sampling
  strategies). Pass a strategy object instead (see Changed).
- **Breaking:** `DistributionWithInvCDF` from
  `pyapprox.quadrature.sampling.halton` (it typed the removed
  `distribution=` argument; see Changed). The variance-based
  sensitivity analyses keep their own protocol of that name in
  `pyapprox.sensitivity.variance_based.sample_based`.

## [2.0.0] - 2026-06-07

Ground-up redesign of the library. See the
[v1 → v2 migration guide](docs/migrations/v1-to-v2.md); the summary below
is the headline view.

### Changed (breaking)

- Minimum Python raised from 3.6 to 3.11; NumPy 2.0+ now required.
- Repository restructured as a monorepo publishing three packages:
  `pyapprox` (core), `pyapprox-benchmarks`, `pyapprox-tutorials`.
- All array handling now flows through explicit backend objects
  (`NumpyBkd`, `TorchBkd` in `pyapprox.util.backends`); most classes are
  generic over the array type and take a `bkd` argument.
- Subpackages renamed: `variables` → `probability`, `multifidelity` →
  `statest`, `bayes` → `inverse`, `analysis` → `sensitivity`.
- Functional factories replaced by direct class instantiation:
  `setup_benchmark` → benchmark classes in `pyapprox_benchmarks`;
  `get_estimator` → estimator classes in `pyapprox.statest`;
  `approximate`/`adaptive_approximate` → per-method fitter classes.
- `IndependentMarginalsVariable` replaced by `IndependentJoint` plus
  explicit marginal classes implementing `MarginalProtocol`.
- `GaussianProcess` replaced by `ExactGaussianProcess`,
  `TorchExactGaussianProcess`, `VariationalGaussianProcess`, and
  `DeepGaussianProcess`.
- Build system moved from setuptools+Cython to hatchling+hatch-vcs;
  versions are derived from git tags.
- Docs/tutorials moved from Sphinx/sphinx-gallery to a Quarto site built
  from `pyapprox-tutorials`.

### Added

- Backend abstraction with interchangeable NumPy and Torch (GPU-capable)
  backends.
- New subpackages: `ode` (steppers/operators), `generative` (including
  flow matching), `risk`, `statest.groupacv` (group ACV estimators),
  `statest.aetc` (AETC family), `surrogates.kle`, `surrogates.supn`,
  `surrogates.mfnets`, GP adaptive-sampling builders.
- Optional extras: `fem`, `umbridge`, `numba`, `parallel`, `cvxpy`, `rol`,
  `runtime-extras`, `dev`.
- Typed public API (`Typing :: Typed`), mypy-strict codebase, import-linter
  architecture checks.

### Removed

- Compiled Cython extensions (replaced by optional Numba kernels).
- `scikit-learn` dependency and code paths.
- Top-level `pyapprox` convenience namespace (root exposes `__version__`
  only).
- `setup_benchmark`, `list_benchmarks`, `get_estimator`,
  `compare_estimator_variances`, `approximate`, `adaptive_approximate`.
- `analysis.convergence_studies`, `analysis.parameter_sweeps`.

## [1.0.3] - and earlier

Final 1.x releases (1.0, 1.0.2, 1.0.3) predate this changelog. See the
[legacy-master branch](https://github.com/sandialabs/pyapprox/tree/legacy-master)
for the 1.x codebase.

[Unreleased]: https://github.com/sandialabs/pyapprox/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/sandialabs/pyapprox/compare/legacy-master...v2.0.0
