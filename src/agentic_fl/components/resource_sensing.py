"""Gap 1 Component: Resource-Aware Sensing & Dropout Prediction.

Addresses Gap 1: Straggler and dropout vulnerability under heterogeneous IoT resources.
Provides predictive filtering of battery depletion and stochastic communication dropouts.
"""
from typing import List, Dict, Any, Tuple
from ..state import ClientState


class ResourceAwareSensing:
    """Predictive filter for device battery degradation and dropout risks."""

    def __init__(self, enabled: bool = True, min_battery_floor: float = 0.15, max_dropout_threshold: float = 0.35):
        self.enabled = enabled
        self.min_battery_floor = min_battery_floor
        self.max_dropout_threshold = max_dropout_threshold

    def filter_viable_clients(self, clients: List[ClientState]) -> Tuple[List[ClientState], List[int]]:
        """Filters out high-risk devices if enabled. Returns (viable_clients, excluded_cids)."""
        if not self.enabled:
            # Ablation mode: Pass-through all clients regardless of resource state
            return list(clients), []

        viable = []
        excluded_cids = []
        for c in clients:
            if c.battery < self.min_battery_floor or c.dropout_prob >= self.max_dropout_threshold:
                excluded_cids.append(c.cid)
            else:
                viable.append(c)

        # Fallback: if over-filtering leaves fewer than 4 clients, relax threshold
        if len(viable) < 4:
            sorted_by_battery = sorted(clients, key=lambda c: c.battery, reverse=True)
            viable = sorted_by_battery[:max(4, len(clients))]
            excluded_cids = [c.cid for c in clients if c not in viable]

        return viable, excluded_cids

    def score_client_reliability(self, c: ClientState) -> float:
        """Computes a reliability score in [0, 1]. Higher is better."""
        if not self.enabled:
            return 1.0
        # Battery reserve weight 0.5, inverse dropout weight 0.3, bandwidth weight 0.2
        norm_bw = min(1.0, c.bandwidth_mbps / 5.0)
        score = (c.battery * 0.5) + ((1.0 - c.dropout_prob) * 0.3) + (norm_bw * 0.2)
        return float(score)

