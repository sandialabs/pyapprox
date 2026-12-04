# Design principles: one source of truth, separable, extensible by injection, efficient

Every design in pyapprox is checked against four properties. When a design
is proposed or reviewed, say which property each choice serves, and treat
a choice that serves none as suspect. The more specific conventions
(consumer-owned protocols, the `Derivatives` bundle, no registries, where
`bkd` comes from) are these principles applied to one area.

## 1. One source of truth

Every fact has exactly one owner. Everything else reads the fact from
that owner or derives it from facts it does own. A fact is anything two
pieces of code must agree on: a measure, the backend, `nvars`, a
polynomial family and its map, a level, the values at a set of points,
which statistic a cache holds.

**Check.** For each constructor argument, ask whether another argument
(or an object reachable from one) already determines it. If so, the
argument is a second source: remove it and read the fact from the owner.
If two values must agree and nothing compares them, that is a defect
even when every current caller happens to pass consistent values.

**In the code.**
- `bkd` is read from an injected collaborator (`self._system.bkd()`)
  rather than taken beside it.
- A `Cubature` derives its measure: `measure()` returns the pushforward
  of the rule's `reference_measure()` by the transform. Nobody passes the
  measure in, so it cannot disagree with the points and weights.
- A rule's points and weights come from one call, so the weights always
  belong to the points they are applied to.

**Failures this prevents.**
- A measure attached as a label after construction (a `marginal=`
  argument naming what some prebuilt weights integrate against): the
  label and the weights are two sources.
- Points mapped through one object while the weights come from another,
  so the weights integrate against a different measure than the points
  imply.
- The same bases or marginals passed to a fitter and again to the
  statistics computed from its result, checked only by count.
- One quantity stored twice, computed by two formulas that agree only up
  to rounding.

**Derived copies are fine** when they are computed once from the owner
and cannot go stale (immutable snapshots, caches keyed by everything
they depend on). A copy that can be updated independently is a second
source.

## 2. Separable

One object per concern. A concern is never folded into another object's
constructor, flag or mode.

**Check.** Can each concern be replaced without touching the others? A
boolean or string argument that switches behavior usually marks two
concerns fused into one object.

**In the code.**
- Cubature separates the reference rule (points and weights on a
  reference measure), the transform (moves points), and the measure
  (derived). A quasi-Monte Carlo sampler returns points on the unit cube
  only; reaching a distribution is `CubatureSequence(sampler,
  InverseCDFTransform(joint))`, not a `distribution=` argument on the
  sampler.
- A sampling or fitting procedure takes its data and returns a result;
  it does not also own the policy that decides what to sample next.

**Failures this prevents.** Mode flags whose meaning changes what a
method returns; constructors that build their own collaborators, so a
dependent-input transform or a different rule has nowhere to plug in.

## 3. Extensible by injection

New behavior is a new implementation of a protocol that its consumer
owns, passed in by the caller. Nothing in the library enumerates the
implementations. See "Protocol Design" and "Extensibility Requirements"
in the repository instructions.

**Shared state is injected too.** A cache, a stored sequence or a store
of evaluated values is an object that owns its data and is passed to
every consumer that shares it. Sharing is passing one object to several
consumers, never a module-level cache or a lookup by name.

**Check.** Can a user add a new rule, transform, indicator or store
without editing the library? Is any state shared through a global?

**In the code.**
- `canonical_leja_sequence(marginal, bkd)` builds one Leja sequence that
  extends on request; passing the same object as `sequence=` to several
  `LejaLagrangeFactory` instances shares one computation across
  variables.
- Experimental-design quadrature takes strategy objects
  (`create_kl_oed_objective(outer_strategy=, inner_strategy=)`), not
  strategy names.

**Combined with one source of truth.** An injected shared object should
carry the facts that decide whether it fits its consumer (for a point
sequence, the measure it was built for), so a mismatched pairing is
detected rather than producing wrong numbers.

## 4. Efficient

A design never costs speed on a hot path.

**Check.**
- Capability decisions and validation happen once, at construction (the
  `Derivatives` bundle is built once; consumers branch on it once), never
  per call.
- Expensive computations shared by several consumers go through an
  injected store, so they run once.
- Protocol and `isinstance` checks sit at public boundaries, not inside
  loops.
- An immutable value that only grows (an append-only store of points and
  values) can be read concurrently without locks; prefer it to a mutable
  structure guarded by one.

**Never** trade correctness or one of the other three principles for
speed silently: if a faster path needs a shortcut, it is a separate
implementation of the same protocol, chosen by the caller.
