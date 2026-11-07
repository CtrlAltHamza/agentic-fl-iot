"""Typed tools callable by the Agentic FL Controller."""
from typing import List, Dict, Any, Optional
import numpy as np
from .state import ClientState, RoundRecord
from .env import estimate_client_cost
from .metrics import compute_jains_fairness_index


def tool_inspect_fleet_state(clients: List[ClientState]) -> Dict[str, Any]:
    """Inspects all devices: battery levels, bandwidth, compute speed, dropout risk."""
    viable_cids = []
    low_battery_cids = []
    high_dropout_cids = []
    device_summaries = []

    for c in clients:
        hazard_score = (1.0 - c.battery) * 0.5 + c.dropout_prob * 0.5
        device_summaries.append({
            "cid": c.cid,
            "battery": round(c.battery, 3),
            "bandwidth_mbps": round(c.bandwidth_mbps, 2),
            "compute_speed": round(c.compute_speed, 2),
            "dropout_prob": round(c.dropout_prob, 2),
            "n_samples": c.n_samples,
            "total_participations": c.total_participations,
            "hazard_score": round(hazard_score, 3)
        })
        if c.battery < 0.15:
            low_battery_cids.append(c.cid)
        elif c.dropout_prob >= 0.35:
            high_dropout_cids.append(c.cid)
        else:
            viable_cids.append(c.cid)

    return {
        "total_devices": len(clients),
        "viable_devices_count": len(viable_cids),
        "low_battery_cids": low_battery_cids,
        "high_dropout_cids": high_dropout_cids,
        "viable_cids": viable_cids,
        "devices": device_summaries
    }


def tool_estimate_latency_energy(
    cids: List[int],
    clients: List[ClientState],
    epochs: int = 1,
    client_epochs: Optional[Dict[int, int]] = None,
    compress: bool = False,
    model_bytes: int = 4000
) -> Dict[str, Any]:
    """Simulates round time (straggler identification), energy burn, and battery impact."""
    client_dict = {c.cid: c for c in clients}
    client_times = {}
    client_energies = {}
    client_drains = {}

    for cid in cids:
        if cid in client_dict:
            c = client_dict[cid]
            ep = client_epochs.get(cid, epochs) if client_epochs else epochs
            t, e, drain = estimate_client_cost(c, model_bytes, ep, compress)
            client_times[cid] = round(t, 4)
            client_energies[cid] = round(e, 4)
            client_drains[cid] = round(drain, 4)

    if not client_times:
        return {"round_time_s": 0.0, "total_energy_j": 0.0, "straggler_cid": None}

    max_t = max(client_times.values())
    straggler_cid = [cid for cid, t in client_times.items() if t == max_t][0]
    total_energy = sum(client_energies.values())

    return {
        "round_time_s": round(max_t, 3),
        "total_energy_j": round(total_energy, 2),
        "straggler_cid": straggler_cid,
        "straggler_latency_s": round(max_t, 3),
        "individual_latencies": client_times,
        "individual_energies": client_energies,
        "individual_drains": client_drains
    }


def tool_audit_class_coverage(cids: List[int], clients: List[ClientState]) -> Dict[str, Any]:
    """Audits class representation across selected clients to prevent non-IID bias."""
    client_dict = {c.cid: c for c in clients}
    aggregated_classes: Dict[int, int] = {}

    for cid in cids:
        if cid in client_dict:
            for k, v in client_dict[cid].class_counts.items():
                aggregated_classes[k] = aggregated_classes.get(k, 0) + v

    missing_classes = []
    # Assuming 6 classes for HAR (0 to 5)
    for c_id in range(6):
        if aggregated_classes.get(c_id, 0) == 0:
            missing_classes.append(c_id)

    total_samples = sum(aggregated_classes.values())
    entropy = 0.0
    if total_samples > 0:
        for count in aggregated_classes.values():
            p = count / total_samples
            if p > 0:
                entropy -= p * np.log2(p)

    return {
        "aggregated_class_counts": aggregated_classes,
        "total_samples": total_samples,
        "missing_classes": missing_classes,
        "classes_covered": len(aggregated_classes),
        "class_balance_entropy": round(float(entropy), 3)
    }


def tool_check_participation_fairness(
    cids: List[int],
    clients: List[ClientState],
    history: List[RoundRecord]
) -> Dict[str, Any]:
    """Computes participation distribution, starved devices, and projected Jain's index."""
    current_counts = [c.total_participations for c in clients]
    projected_counts = list(current_counts)
    for cid in cids:
        if 0 <= cid < len(projected_counts):
            projected_counts[cid] += 1

    current_jain = compute_jains_fairness_index(current_counts)
    projected_jain = compute_jains_fairness_index(projected_counts)

    # Detect starved devices (bottom 25% of selection counts)
    mean_count = float(np.mean(current_counts)) if current_counts else 0.0
    starved_cids = [c.cid for c in clients if c.total_participations < max(1.0, mean_count * 0.5)]

    return {
        "current_jains_index": round(current_jain, 3),
        "projected_jains_index": round(projected_jain, 3),
        "starved_device_count": len(starved_cids),
        "starved_cids": starved_cids[:5]  # top 5 most starved
    }


def tool_verify_hard_constraints(
    cids: List[int],
    clients: List[ClientState],
    min_clients: int = 4,
    max_clients: int = 8,
    min_battery: float = 0.15
) -> Dict[str, Any]:
    """Verifies proposed decision against hard system constraints. Returns violation feedback."""
    violations = []
    client_dict = {c.cid: c for c in clients}

    # Constraint 1: Valid client IDs
    invalid_cids = [cid for cid in cids if cid not in client_dict]
    if invalid_cids:
        violations.append(f"Invalid Client IDs proposed: {invalid_cids}. Valid range is 0 to {len(clients)-1}.")

    # Constraint 2: Uniqueness
    if len(cids) != len(set(cids)):
        violations.append(f"Duplicate Client IDs found: {[c for c in cids if cids.count(c) > 1]}.")

    # Constraint 3: Quota bounds
    if len(cids) < min_clients:
        violations.append(f"Client quota violated: selected {len(cids)} < minimum required {min_clients}.")
    elif len(cids) > max_clients:
        violations.append(f"Client quota violated: selected {len(cids)} > maximum allowed {max_clients}.")

    # Constraint 4: Battery floor
    depleted_cids = []
    for cid in cids:
        if cid in client_dict and client_dict[cid].battery < min_battery:
            depleted_cids.append((cid, round(client_dict[cid].battery, 3)))
    if depleted_cids:
        violations.append(f"Low battery violation: Clients {depleted_cids} have battery below {min_battery*100}%.")

    is_valid = len(violations) == 0
    feedback = "All constraints satisfied." if is_valid else "; ".join(violations)

    return {
        "is_valid": is_valid,
        "violations": violations,
        "feedback": feedback
    }

