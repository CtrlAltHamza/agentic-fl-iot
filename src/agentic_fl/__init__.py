"""Agentic Federated Edge Learning for Resource-Constrained IoT (Phase 2)."""

from .agent import AgenticFLController
from .baselines import RandomSelector, FedCSGreedySelector
from .fedavg import run_fedavg
from .state import ClientState, Decision, RoundRecord, TrajectoryRecord, TrajectoryStep
from .tools import (
    tool_inspect_fleet_state,
    tool_estimate_latency_energy,
    tool_audit_class_coverage,
    tool_check_participation_fairness,
    tool_verify_hard_constraints
)
from .components import ResourceAwareSensing, AdaptiveBudgeting, ReflectiveMemoryGuardrail
from .metrics import summarize, compute_jains_fairness_index

__all__ = [
    "AgenticFLController",
    "RandomSelector",
    "FedCSGreedySelector",
    "run_fedavg",
    "ClientState",
    "Decision",
    "RoundRecord",
    "TrajectoryRecord",
    "TrajectoryStep",
    "tool_inspect_fleet_state",
    "tool_estimate_latency_energy",
    "tool_audit_class_coverage",
    "tool_check_participation_fairness",
    "tool_verify_hard_constraints",
    "ResourceAwareSensing",
    "AdaptiveBudgeting",
    "ReflectiveMemoryGuardrail",
    "summarize",
    "compute_jains_fairness_index",
]
