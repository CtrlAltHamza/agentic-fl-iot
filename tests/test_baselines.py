"""Unit tests for baseline controllers and reproducibility."""
import numpy as np
from src.agentic_fl import env, fedavg
from src.agentic_fl.baselines import RandomSelector, FedCSGreedySelector
from src.agentic_fl.agent import AgenticFLController


def test_baselines_contract():
    clients = env.make_clients([100] * 10, seed=42)

    # RandomSelector
    r_ctrl = RandomSelector(k=4, seed=0)
    d_rand = r_ctrl.decide(1, clients, [])
    assert len(d_rand.selected) == 4
    assert d_rand.local_epochs == 1

    # FedCSGreedySelector
    f_ctrl = FedCSGreedySelector(k=4, deadline_s=2.0, seed=0)
    d_fedcs = f_ctrl.decide(1, clients, [])
    assert len(d_fedcs.selected) >= 4
    assert d_fedcs.local_epochs == 1


def test_agentic_reproducibility():
    clients1 = env.make_clients([100] * 10, seed=42)
    clients2 = env.make_clients([100] * 10, seed=42)

    ctrl1 = AgenticFLController(k=4, seed=123)
    ctrl2 = AgenticFLController(k=4, seed=123)

    d1 = ctrl1.decide(1, clients1, [])
    d2 = ctrl2.decide(1, clients2, [])

    assert d1.selected == d2.selected
    assert d1.client_epochs == d2.client_epochs
    assert d1.compress == d2.compress

