"""OSCAR: Trajectory-Optimized Offline Reinforcement Learning for Short-Video ABR."""

from .config import OSCARConfig
from .metrics import (
    SessionMetrics,
    compute_session_utility,
    compute_step_reward,
    conditional_watch_probability,
    paired_bootstrap_ci,
)
from .models import (
    DeployedOSCARPolicy,
    DistributionalCritic,
    LayerNormResidualMLP,
    OSCARNetwork,
    PolicyNetwork,
    TemporalFeatureExtractor,
)
from .losses import CRRLoss, CategoricalTDLoss
from .trajectory_optimizer import (
    CurationStats,
    RawStepRecord,
    SimulatorBackedTrajectoryOptimizer,
    compute_adaptive_buffer_threshold,
    compute_qoe_feasibility,
)
from .agent import OSCARAgent

__all__ = [
    "OSCARConfig",
    "SessionMetrics",
    "compute_session_utility",
    "compute_step_reward",
    "conditional_watch_probability",
    "paired_bootstrap_ci",
    "OSCARNetwork",
    "DeployedOSCARPolicy",
    "TemporalFeatureExtractor",
    "DistributionalCritic",
    "PolicyNetwork",
    "LayerNormResidualMLP",
    "CategoricalTDLoss",
    "CRRLoss",
    "SimulatorBackedTrajectoryOptimizer",
    "RawStepRecord",
    "CurationStats",
    "compute_qoe_feasibility",
    "compute_adaptive_buffer_threshold",
    "OSCARAgent",
]
