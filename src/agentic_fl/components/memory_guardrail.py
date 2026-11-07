"""Gap 3 Component: Long-term Participation Memory & Reflective Guardrails.

Addresses Gap 3: Memoryless coordination, client starvation, and unverified actions.
Maintains participation history, calculates fairness deficiencies, and enforces
reflective guardrails with automated self-correction before round execution.
"""
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from ..state import ClientState, RoundRecord
from ..tools import tool_verify_hard_constraints


class ReflectiveMemoryGuardrail:
    """Stateful participation tracker and reflective constraint validator."""

    def __init__(self, enabled: bool = True, min_clients: int = 4, max_clients: int = 8, min_battery: float = 0.15):
        self.enabled = enabled
        self.min_clients = min_clients
        self.max_clients = max_clients
        self.min_battery = min_battery
        self.reflection_history: List[str] = []

    def get_fairness_weights(self, clients: List[ClientState]) -> Dict[int, float]:
        """Calculates deficiency bonus weights. Starved clients get higher weights."""
        if not self.enabled:
            return {c.cid: 1.0 for c in clients}

        participations = [c.total_participations for c in clients]
        max_p = max(participations) if participations else 1
        weights = {}
        for c in clients:
            deficit = max_p - c.total_participations
            weights[c.cid] = 1.0 + float(deficit) * 0.2
        return weights

    def validate_and_reflect(
        self,
        proposed_cids: List[int],
        clients: List[ClientState]
    ) -> Tuple[bool, List[int], Optional[str]]:
        """Verifies constraints. If violated, executes reflective repair."""
        if not self.enabled:
            # Ablation mode: Bypass guardrails and reflection
            return True, proposed_cids, None

        report = tool_verify_hard_constraints(
            proposed_cids, clients, self.min_clients, self.max_clients, self.min_battery
        )

        if report["is_valid"]:
            return True, proposed_cids, None

        # Guardrail triggered: Execute reflection & repair
        reflection_feedback = report["feedback"]
        self.reflection_history.append(reflection_feedback)

        client_map = {c.cid: c for c in clients}
        # Repair 1: Remove depleted or invalid clients
        repaired = [cid for cid in proposed_cids if cid in client_map and client_map[cid].battery >= self.min_battery]
        repaired = list(dict.fromkeys(repaired))  # deduplicate

        # Repair 2: If too few, draw viable replacement clients with highest fairness deficit
        if len(repaired) < self.min_clients:
            weights = self.get_fairness_weights(clients)
            viable_candidates = [
                c.cid for c in clients
                if c.cid not in repaired and c.battery >= self.min_battery
            ]
            # Sort viable by fairness weight descending
            viable_candidates.sort(key=lambda cid: weights.get(cid, 1.0), reverse=True)
            needed = self.min_clients - len(repaired)
            repaired.extend(viable_candidates[:needed])

        # Repair 3: If too many, trim down to max_clients
        if len(repaired) > self.max_clients:
            repaired = repaired[:self.max_clients]

        return False, sorted(repaired), reflection_feedback
