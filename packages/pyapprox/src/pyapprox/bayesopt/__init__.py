"""Bayesian optimization module for pyapprox.

Provides ask/tell/step/run workflows, stateless acquisition functions,
multi-start acquisition optimization, and batch selection strategies.
"""

from pyapprox.bayesopt.acquisition import (
    ExpectedImprovement,
    ProbabilityOfImprovement,
    UpperConfidenceBound,
)
from pyapprox.bayesopt.acquisition_optimizer import (
    AcquisitionOptimizer,
    CandidateGeneratorProtocol,
    SobolCandidateGenerator,
    UniformRandomCandidateGenerator,
)
from pyapprox.bayesopt.batch import KrigingBeliever
from pyapprox.bayesopt.convergence import (
    AcquisitionToleranceCriterion,
    ConvergenceCriterionProtocol,
    DistanceToleranceCriterion,
    ValueToleranceCriterion,
)
from pyapprox.bayesopt.domain import BoxDomain
from pyapprox.bayesopt.fitter_adapter import (
    GPFitterAdapter,
    GPFixedFitterAdapter,
    GPIncrementalFitterAdapter,
)
from pyapprox.bayesopt.hp_schedule import (
    AlwaysOptimizeSchedule,
    EveryKSchedule,
    GeometricSchedule,
    HPRefitScheduleProtocol,
)
from pyapprox.bayesopt.math_utils import normal_cdf, normal_pdf
from pyapprox.bayesopt.optimizer import BayesianOptimizer
from pyapprox.bayesopt.protocols import (
    AcquisitionContext,
    AcquisitionFunctionProtocol,
    AcquisitionOptimizerProtocol,
    BatchStrategyProtocol,
    BODomainProtocol,
    RefitFitterProtocol,
    SurrogateFitterProtocol,
    SurrogateProtocol,
)
from pyapprox.bayesopt.state import (
    AskResult,
    BestResult,
    BOState,
    ConvergenceContext,
    RunResult,
    StepResult,
)

__all__ = [
    "AcquisitionContext",
    "AcquisitionFunctionProtocol",
    "AcquisitionOptimizer",
    "AcquisitionOptimizerProtocol",
    "AcquisitionToleranceCriterion",
    "CandidateGeneratorProtocol",
    "AlwaysOptimizeSchedule",
    "AskResult",
    "BatchStrategyProtocol",
    "BayesianOptimizer",
    "BestResult",
    "BODomainProtocol",
    "BOState",
    "BoxDomain",
    "ConvergenceContext",
    "ConvergenceCriterionProtocol",
    "DistanceToleranceCriterion",
    "EveryKSchedule",
    "ExpectedImprovement",
    "GeometricSchedule",
    "GPFitterAdapter",
    "GPFixedFitterAdapter",
    "GPIncrementalFitterAdapter",
    "HPRefitScheduleProtocol",
    "KrigingBeliever",
    "ProbabilityOfImprovement",
    "RefitFitterProtocol",
    "RunResult",
    "StepResult",
    "SobolCandidateGenerator",
    "SurrogateFitterProtocol",
    "SurrogateProtocol",
    "UniformRandomCandidateGenerator",
    "UpperConfidenceBound",
    "ValueToleranceCriterion",
    "normal_cdf",
    "normal_pdf",
]
