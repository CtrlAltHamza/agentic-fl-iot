"""Summary metrics and statistical fairness computations for Federated Learning."""
from typing import List, Dict, Any, Optional
import numpy as np
from .state import RoundRecord, ClientState


def compute_jains_fairness_index(counts: List[int]) -> float:
    """Computes Jain's Fairness Index over client selection counts: (sum x)^2 / (n * sum x^2)."""
    arr = np.array(counts, dtype=np.float64)
    n = len(arr)
    if n == 0 or np.all(arr == 0):
        return 1.0
    sum_val = float(np.sum(arr))
    sum_sq = float(np.sum(arr ** 2))
    if sum_sq == 0:
        return 1.0
    return float((sum_val ** 2) / (n * sum_sq))


def summarize(history: List[RoundRecord], clients: Optional[List[ClientState]] = None, target: float = 0.5) -> Dict[str, Any]:
    reach = next((h.round for h in history if h.accuracy >= target), None)
    total_selected = sum(h.n_selected for h in history)
    total_dropped = sum(h.n_dropped for h in history)
    dropped_ratio = (total_dropped / total_selected) if total_selected > 0 else 0.0

    participations = [c.total_participations for c in clients] if clients else []
    fairness = compute_jains_fairness_index(participations) if participations else 1.0
    remaining_batteries = [c.battery for c in clients] if clients else []
    exhausted_clients = sum(1 for b in remaining_batteries if b <= 0.05) if remaining_batteries else 0

    return {
        "final_accuracy": history[-1].accuracy if history else 0.0,
        "best_accuracy": max((h.accuracy for h in history), default=0.0),
        "final_loss": history[-1].loss if history else 0.0,
        "rounds_to_target": reach,
        "target_accuracy": target,
        "total_comm_mb": sum(h.comm_mb for h in history),
        "total_energy_j": sum(h.energy_j for h in history),
        "total_sim_time_s": sum(h.round_time_s for h in history),
        "total_dropped_updates": total_dropped,
        "dropped_update_ratio": dropped_ratio,
        "jains_fairness_index": fairness,
        "exhausted_devices": exhausted_clients,
        "mean_remaining_battery": float(np.mean(remaining_batteries)) if remaining_batteries else 0.0,
    }
