"""Unit tests for typed agent tools."""
import numpy as np
from src.agentic_fl import env, tools


def test_tool_inspect_fleet_state():
    sizes = [100, 150, 200]
    clients = env.make_clients(sizes, seed=42)
    clients[0].battery = 0.10  # low battery
    clients[1].dropout_prob = 0.50  # high dropout
    clients[2].battery = 0.90  # healthy battery
    clients[2].dropout_prob = 0.05  # low dropout

    report = tools.tool_inspect_fleet_state(clients)
    assert report["total_devices"] == 3
    assert 0 in report["low_battery_cids"]
    assert 1 in report["high_dropout_cids"]
    assert 2 in report["viable_cids"]


def test_tool_estimate_latency_energy():
    sizes = [100, 200]
    clients = env.make_clients(sizes, seed=42)
    cids = [0, 1]

    est = tools.tool_estimate_latency_energy(cids, clients, epochs=2)
    assert est["round_time_s"] > 0
    assert est["total_energy_j"] > 0
    assert est["straggler_cid"] in [0, 1]


def test_tool_audit_class_coverage():
    sizes = [100, 100]
    parts_labels = [np.array([0]*50 + [1]*50), np.array([2]*50 + [3]*50)]
    clients = env.make_clients(sizes, parts_labels=parts_labels, seed=42)

    cov = tools.tool_audit_class_coverage([0, 1], clients)
    assert cov["classes_covered"] == 4
    assert 4 in cov["missing_classes"]
    assert 5 in cov["missing_classes"]


def test_tool_verify_hard_constraints():
    clients = env.make_clients([100, 100, 100, 100, 100], seed=42)
    clients[0].battery = 0.10  # low battery

    # Valid case
    valid_res = tools.tool_verify_hard_constraints([1, 2, 3, 4], clients, min_clients=4, max_clients=5)
    assert valid_res["is_valid"] is True

    # Low battery violation
    bad_res = tools.tool_verify_hard_constraints([0, 1, 2, 3], clients, min_battery=0.15)
    assert bad_res["is_valid"] is False
    assert any("Low battery" in v for v in bad_res["violations"])

    # Invalid client ID
    invalid_id_res = tools.tool_verify_hard_constraints([99, 1, 2, 3], clients)
    assert invalid_id_res["is_valid"] is False
    assert any("Invalid Client IDs" in v for v in invalid_id_res["violations"])
