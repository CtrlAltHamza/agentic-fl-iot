"""Agentic Federated Learning Controller with ReAct Loop, Tools, and Reflective Guardrails."""
import os
import json
from typing import List, Dict, Any, Optional
import numpy as np

from .state import ClientState, Decision, RoundRecord, TrajectoryRecord, TrajectoryStep
from .tools import (
    tool_inspect_fleet_state,
    tool_estimate_latency_energy,
    tool_audit_class_coverage,
    tool_check_participation_fairness,
    tool_verify_hard_constraints
)
from .components import ResourceAwareSensing, AdaptiveBudgeting, ReflectiveMemoryGuardrail


class AgenticFLController:
    """Autonomous Agentic Orchestrator for Federated Edge Learning."""

    def __init__(
        self,
        k: int = 8,
        min_k: int = 4,
        enable_resource_sensing: bool = True,
        enable_adaptive_budget: bool = True,
        enable_reflective_guardrail: bool = True,
        log_trajectories: bool = True,
        seed: int = 0
    ):
        self.k = k
        self.min_k = min_k
        self.rng = np.random.default_rng(seed)
        self.log_trajectories = log_trajectories

        # Gap-specific modular components (ablation switchable)
        self.sensing = ResourceAwareSensing(enabled=enable_resource_sensing)
        self.budgeting = AdaptiveBudgeting(enabled=enable_adaptive_budget)
        self.guardrail = ReflectiveMemoryGuardrail(
            enabled=enable_reflective_guardrail,
            min_clients=min_k,
            max_clients=k,
            min_battery=0.15
        )

        self.trajectories: List[TrajectoryRecord] = []
        self.total_tool_calls: int = 0
        self.total_reflections: int = 0

    def decide(self, rnd: int, clients: List[ClientState], history: List[RoundRecord]) -> Decision:
        """Executes one round of Agentic ReAct decision-making with reflective guardrails."""
        traj = TrajectoryRecord(round=rnd)

        # ---------------------------------------------------------
        # Step 1: Perception & Fleet Inspection (Tool Call 1)
        # ---------------------------------------------------------
        thought_1 = f"Round {rnd}: Analyzing device battery levels, uplink bandwidth, and dropout hazard."
        fleet_report = tool_inspect_fleet_state(clients)
        self.total_tool_calls += 1
        traj.thoughts.append(thought_1)
        traj.steps.append(TrajectoryStep(
            thought=thought_1,
            tool="tool_inspect_fleet_state",
            tool_input={"total_devices": len(clients)},
            tool_output={
                "viable_count": fleet_report["viable_devices_count"],
                "low_battery": fleet_report["low_battery_cids"],
                "high_dropout": fleet_report["high_dropout_cids"]
            }
        ).to_dict())

        # ---------------------------------------------------------
        # Step 2: Gap 1 Filtering & Candidate Scoring
        # ---------------------------------------------------------
        viable_clients, excluded_cids = self.sensing.filter_viable_clients(clients)
        fairness_weights = self.guardrail.get_fairness_weights(viable_clients)

        # Composite score: reliability score (Gap 1) * fairness deficit weight (Gap 3)
        candidate_scores = []
        for c in viable_clients:
            rel = self.sensing.score_client_reliability(c)
            fw = fairness_weights.get(c.cid, 1.0)
            score = rel * fw
            candidate_scores.append((c.cid, score))

        # Sort candidates by composite score descending
        candidate_scores.sort(key=lambda x: x[1], reverse=True)
        target_k = min(self.k, len(viable_clients))
        proposed_cids = [cid for cid, _ in candidate_scores[:target_k]]

        # ---------------------------------------------------------
        # Step 3: Class Diversity Audit (Tool Call 2)
        # ---------------------------------------------------------
        thought_2 = f"Round {rnd}: Auditing class coverage for candidate set {proposed_cids} under non-IID skew."
        coverage_report = tool_audit_class_coverage(proposed_cids, clients)
        self.total_tool_calls += 1
        traj.thoughts.append(thought_2)
        traj.steps.append(TrajectoryStep(
            thought=thought_2,
            tool="tool_audit_class_coverage",
            tool_input={"cids": proposed_cids},
            tool_output={
                "classes_covered": coverage_report["classes_covered"],
                "missing_classes": coverage_report["missing_classes"],
                "entropy": coverage_report["class_balance_entropy"]
            }
        ).to_dict())

        # If a class is missing and we have available viable clients who possess it, swap in
        if coverage_report["missing_classes"] and len(viable_clients) > target_k:
            missing_target = coverage_report["missing_classes"][0]
            for c in viable_clients[target_k:]:
                if c.class_counts.get(missing_target, 0) > 0 and proposed_cids:
                    # Replace lowest scoring candidate
                    proposed_cids[-1] = c.cid
                    break

        # ---------------------------------------------------------
        # Step 4: Latency & Energy Simulation (Tool Call 3)
        # ---------------------------------------------------------
        thought_3 = f"Round {rnd}: Simulating round execution latency and straggler risk."
        cost_report = tool_estimate_latency_energy(proposed_cids, clients, epochs=1)
        self.total_tool_calls += 1
        traj.thoughts.append(thought_3)
        traj.steps.append(TrajectoryStep(
            thought=thought_3,
            tool="tool_estimate_latency_energy",
            tool_input={"cids": proposed_cids},
            tool_output={
                "round_time_s": cost_report["round_time_s"],
                "total_energy_j": cost_report["total_energy_j"],
                "straggler_cid": cost_report["straggler_cid"]
            }
        ).to_dict())

        # ---------------------------------------------------------
        # Step 5: Fairness & Starvation Check (Tool Call 4)
        # ---------------------------------------------------------
        thought_4 = f"Round {rnd}: Evaluating participation distribution and Jain's fairness index."
        fairness_report = tool_check_participation_fairness(proposed_cids, clients, history)
        self.total_tool_calls += 1
        traj.thoughts.append(thought_4)
        traj.steps.append(TrajectoryStep(
            thought=thought_4,
            tool="tool_check_participation_fairness",
            tool_input={"cids": proposed_cids},
            tool_output={
                "current_jains": fairness_report["current_jains_index"],
                "projected_jains": fairness_report["projected_jains_index"],
                "starved_count": fairness_report["starved_device_count"]
            }
        ).to_dict())

        # ---------------------------------------------------------
        # Step 6: Gap 2 Adaptive Budgeting Allocation
        # ---------------------------------------------------------
        client_epochs, compress = self.budgeting.allocate_budgets(proposed_cids, clients, rnd)

        traj.proposed_decision = {
            "selected": sorted(proposed_cids),
            "client_epochs": client_epochs,
            "compress": compress
        }

        # ---------------------------------------------------------
        # Step 7: Reflective Guardrail Verification & Repair
        # ---------------------------------------------------------
        is_valid, final_cids, reflection_feedback = self.guardrail.validate_and_reflect(proposed_cids, clients)

        reflection_count = 0
        if not is_valid and reflection_feedback is not None:
            reflection_count += 1
            self.total_reflections += 1
            reflection_thought = (
                f"GUARDRAIL RE-PLANNING: Proposed set violated constraints ({reflection_feedback}). "
                f"Reflecting on device state and substituting viable, starved nodes -> Final set: {final_cids}."
            )
            traj.thoughts.append(reflection_thought)
            traj.reflections.append(reflection_thought)
            # Recompute budgeting for repaired set
            client_epochs, compress = self.budgeting.allocate_budgets(final_cids, clients, rnd)

        final_cids = sorted(final_cids)
        decision = Decision(
            selected=final_cids,
            local_epochs=1,
            client_epochs=client_epochs,
            compress=compress,
            reasoning=(
                f"Round {rnd}: Selected {len(final_cids)} clients with adaptive epochs "
                f"{set(client_epochs.values())} (Compress={compress}, Reflections={reflection_count})."
            ),
            tool_calls=traj.steps,
            reflection_count=reflection_count
        )

        traj.final_decision = decision.to_dict()
        if self.log_trajectories:
            self.trajectories.append(traj)

        return decision

    def save_trajectory_logs(self, directory: str = "logs"):
        """Saves representative trajectory logs to disk."""
        os.makedirs(directory, exist_ok=True)
        for i, traj in enumerate(self.trajectories[:5]):  # save first 5 rounds as sample
            path = os.path.join(directory, f"trajectory_round_{traj.round:02d}.json")
            with open(path, "w") as f:
                json.dump(traj.to_dict(), f, indent=2)

