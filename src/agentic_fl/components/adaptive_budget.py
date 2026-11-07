"""Gap 2 Component: Dynamic Computation & Communication Budgeting.

Addresses Gap 2: Inefficient uniform computation and communication budgets under non-IID skew.
Assigns adaptive local epochs E_i in {1, 2, 3} based on compute speed and class skew,
and toggles gradient compression for bandwidth-constrained links.
"""
from typing import List, Dict, Any, Tuple
from ..state import ClientState


class AdaptiveBudgeting:
    """Computes personalized local epoch budgets and compression decisions."""

    def __init__(self, enabled: bool = True, default_epochs: int = 1):
        self.enabled = enabled
        self.default_epochs = default_epochs

    def allocate_budgets(
        self,
        selected_cids: List[int],
        clients: List[ClientState],
        global_round: int
    ) -> Tuple[Dict[int, int], bool]:
        """Returns (client_epochs_dict, compress_flag)."""
        if not self.enabled:
            # Ablation mode: Fixed static epochs (E=1) and no compression
            return {cid: self.default_epochs for cid in selected_cids}, False

        client_map = {c.cid: c for c in clients}
        client_epochs = {}
        low_bw_count = 0

        for cid in selected_cids:
            if cid not in client_map:
                client_epochs[cid] = self.default_epochs
                continue

            c = client_map[cid]
            if c.bandwidth_mbps < 1.0:
                low_bw_count += 1

            # Determine adaptive epochs based on compute speed and sample size
            # Fast devices (compute_speed >= 1.5) with ample battery (> 0.4) do 2 or 3 epochs
            if c.compute_speed >= 1.5 and c.battery > 0.40 and c.n_samples > 150:
                epochs = 3
            elif c.compute_speed >= 1.0 and c.battery > 0.25:
                epochs = 2
            else:
                epochs = 1

            # In early rounds (1-10), keep epochs balanced to prevent early drift
            if global_round <= 5:
                epochs = min(epochs, 2)

            client_epochs[cid] = epochs

        # Compress if majority of selected nodes are on constrained uplink (< 1.0 Mbps)
        compress = (low_bw_count / max(1, len(selected_cids))) >= 0.5
        return client_epochs, compress

