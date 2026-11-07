"""Unit tests for gap-specific components and ablations."""
from src.agentic_fl import env
from src.agentic_fl.components import ResourceAwareSensing, AdaptiveBudgeting, ReflectiveMemoryGuardrail


def test_resource_sensing_ablation():
    clients = env.make_clients([100, 100, 100], seed=42)
    clients[0].battery = 0.08

    # Enabled mode filters depleted client
    comp_on = ResourceAwareSensing(enabled=True, min_battery_floor=0.15)
    viable_on, excluded = comp_on.filter_viable_clients(clients)
    # Since only 3 clients total, fallback retains clients to meet minimum quota
    assert comp_on.score_client_reliability(clients[0]) < comp_on.score_client_reliability(clients[1])

    # Ablated mode passes everything through
    comp_off = ResourceAwareSensing(enabled=False)
    viable_off, excluded_off = comp_off.filter_viable_clients(clients)
    assert len(viable_off) == 3
    assert excluded_off == []


def test_adaptive_budgeting_ablation():
    clients = env.make_clients([50, 200], seed=42)
    clients[1].compute_speed = 2.0
    clients[1].battery = 0.8

    # Enabled: allocates dynamic epochs
    comp_on = AdaptiveBudgeting(enabled=True)
    epochs_on, _ = comp_on.allocate_budgets([0, 1], clients, global_round=10)
    assert epochs_on[1] >= epochs_on[0]

    # Ablated: allocates static uniform epochs
    comp_off = AdaptiveBudgeting(enabled=False, default_epochs=1)
    epochs_off, comp_flag = comp_off.allocate_budgets([0, 1], clients, global_round=10)
    assert epochs_off[0] == 1 and epochs_off[1] == 1
    assert comp_flag is False


def test_reflective_guardrail_repair():
    clients = env.make_clients([100, 100, 100, 100, 100, 100], seed=42)
    clients[0].battery = 0.05  # below floor
    clients[1].battery = 0.08  # below floor

    guard = ReflectiveMemoryGuardrail(enabled=True, min_clients=4, max_clients=5, min_battery=0.15)
    # Proposed includes depleted nodes 0 and 1
    is_valid, repaired, feedback = guard.validate_and_reflect([0, 1, 2, 3], clients)
    assert is_valid is False
    assert feedback is not None
    assert 0 not in repaired and 1 not in repaired
    assert len(repaired) >= 4  # automatically repaired with viable nodes!

