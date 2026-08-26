"""Private Structural Identification package."""

from .domains import Domain
from .workloads import canonical_workload_scopes, evaluate_workload, marginal_operator
from .functionals import (
    finite_group_integrity_functional,
    state_indicator_functional,
    total_variation_distance,
)
from .uncertainty import IntervalWorkload
from .bounds import (
    IntervalResult,
    IntervalStructuralResult,
    IntervalWorkloadPolytope,
    OptimizationResult,
    WorkloadPolytope,
    interval_structural_bounds,
    linear_structural_interval,
)
from .laplace import (
    LaplaceCertificationResult,
    LaplacePrivacyAccounting,
    LaplaceWorkloadMechanism,
    LaplaceWorkloadRelease,
    laplace_simultaneous_radius,
    laplace_structural_certificate,
)
from .sampling import (
    JointSamplingPrivacyBudget,
    PopulationCertificationResult,
    hoeffding_simultaneous_radius,
    population_structural_certificate,
    sample_empirical_distribution,
)
from .target_aware import (
    DualDirectionPair,
    TargetAwareCertificationResult,
    directional_laplace_radius,
    directional_sampling_radius,
    find_canonical_dual_directions,
    target_aware_structural_certificate,
)

__version__ = "0.1.0"

__all__ = [
    "Domain",
    "canonical_workload_scopes",
    "marginal_operator",
    "evaluate_workload",
    "finite_group_integrity_functional",
    "state_indicator_functional",
    "total_variation_distance",
    "IntervalWorkload",
    "OptimizationResult",
    "WorkloadPolytope",
    "IntervalResult",
    "linear_structural_interval",
    "IntervalWorkloadPolytope",
    "IntervalStructuralResult",
    "interval_structural_bounds",
    "LaplacePrivacyAccounting",
    "LaplaceWorkloadMechanism",
    "LaplaceWorkloadRelease",
    "LaplaceCertificationResult",
    "laplace_simultaneous_radius",
    "laplace_structural_certificate",
    "JointSamplingPrivacyBudget",
    "PopulationCertificationResult",
    "hoeffding_simultaneous_radius",
    "population_structural_certificate",
    "sample_empirical_distribution",
    "DualDirectionPair",
    "TargetAwareCertificationResult",
    "directional_sampling_radius",
    "directional_laplace_radius",
    "find_canonical_dual_directions",
    "target_aware_structural_certificate",
]
