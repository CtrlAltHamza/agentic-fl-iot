"""IoT environment simulator: heterogeneous bandwidth, battery, speed, and failures."""
from typing import List, Optional, Tuple, Dict
import numpy as np
from .state import ClientState

TX_POWER_W = 0.8          # radio transmission power (Watts)
COMPUTE_POWER_W = 2.0     # CPU computation power while training (Watts)
SEC_PER_SAMPLE = 0.002    # reference device execution time per sample per epoch (seconds)
BATTERY_CAPACITY_J = 400.0  # normalized battery scale (Joules)
CRITICAL_BATTERY_FLOOR = 0.05  # battery below 5% results in device shutdown


def make_clients(sizes: List[int], parts_labels: Optional[List[np.ndarray]] = None, seed: int = 0) -> List[ClientState]:
    rng = np.random.default_rng(seed)
    clients = []
    for cid, n in enumerate(sizes):
        b = float(rng.uniform(0.35, 1.0))
        class_counts: Dict[int, int] = {}
        if parts_labels is not None and cid < len(parts_labels):
            y_sub = parts_labels[cid]
            if len(y_sub) > 0:
                uniq, counts = np.unique(y_sub, return_counts=True)
                class_counts = {int(k): int(v) for k, v in zip(uniq, counts)}

        clients.append(ClientState(
            cid=cid,
            bandwidth_mbps=float(rng.choice([0.25, 1.0, 5.0], p=[0.3, 0.4, 0.3])),
            battery=b,
            initial_battery=b,
            compute_speed=float(rng.choice([0.5, 1.0, 2.0], p=[0.3, 0.5, 0.2])),
            dropout_prob=float(rng.choice([0.05, 0.2, 0.4], p=[0.5, 0.3, 0.2])),
            n_samples=int(n),
            class_counts=class_counts
        ))
    return clients


def estimate_client_cost(c: ClientState, model_bytes: int, epochs: int = 1, compress: bool = False) -> Tuple[float, float, float]:
    """Offline estimate (time_s, energy_j, battery_drain) without altering client state."""
    effective_bytes = model_bytes * 0.5 if compress else model_bytes
    train_t = c.n_samples * epochs * SEC_PER_SAMPLE / max(c.compute_speed, 1e-4)
    up_t = (effective_bytes * 8.0) / (max(c.bandwidth_mbps, 1e-4) * 1e6)
    energy = train_t * COMPUTE_POWER_W + up_t * TX_POWER_W
    battery_drain = energy / BATTERY_CAPACITY_J
    return train_t + up_t, energy, battery_drain


def simulate_client_round(c: ClientState, model_bytes: int, epochs: int, rng: np.random.Generator, compress: bool = False) -> Tuple[bool, float, float, int]:
    """Executes a training round for a client. Returns (dropped, time_s, energy_j, bytes_uploaded)."""
    c.total_participations += 1
    effective_bytes = int(model_bytes * 0.5) if compress else model_bytes
    train_t = c.n_samples * epochs * SEC_PER_SAMPLE / max(c.compute_speed, 1e-4)
    up_t = (effective_bytes * 8.0) / (max(c.bandwidth_mbps, 1e-4) * 1e6)
    energy = train_t * COMPUTE_POWER_W + up_t * TX_POWER_W

    dropped = (rng.random() < c.dropout_prob) or (c.battery <= CRITICAL_BATTERY_FLOOR)
    c.battery = max(0.0, c.battery - energy / BATTERY_CAPACITY_J)

    if dropped:
        c.historical_dropouts += 1
        # If dropped, upload was aborted, saving upload energy/bytes
        return True, train_t, train_t * COMPUTE_POWER_W, 0

    return False, train_t + up_t, energy, effective_bytes
