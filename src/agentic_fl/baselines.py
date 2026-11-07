"""Baseline controllers for comparative evaluation against the Agentic FL system."""
from typing import List
import numpy as np
from .state import Decision, ClientState, RoundRecord
from .env import estimate_client_cost


class RandomSelector:
    """Non-agentic baseline: McMahan et al. (AISTATS 2017) FedAvg.

    Uniformly selects clients at random with fixed local epochs (E=1),
    blind to device battery, bandwidth, latency, or dropout probability.
    """
    def __init__(self, k: int = 8, epochs: int = 1, seed: int = 0):
        self.k = k
        self.epochs = epochs
        self.rng = np.random.default_rng(seed)

    def decide(self, rnd: int, clients: List[ClientState], history: List[RoundRecord]) -> Decision:
        n = len(clients)
        sel = self.rng.choice(n, size=min(self.k, n), replace=False)
        return Decision(
            selected=sorted(int(i) for i in sel),
            local_epochs=self.epochs,
            compress=False,
            reasoning=f"Round {rnd}: Random uniform sampling of {len(sel)} clients (McMahan et al. 2017)."
        )


class FedCSGreedySelector:
    """Base-paper heuristic: Nishio & Yonetani (IEEE ICC 2019) FedCS.

    Greedily selects devices with the shortest estimated round latency
    to maximize participating clients within a strict deadline budget (T_max).
    Memoryless: repeatedly starves slow clients and drains fast nodes.
    """
    def __init__(self, k: int = 8, deadline_s: float = 1.2, epochs: int = 1, seed: int = 0):
        self.k = k
        self.deadline_s = deadline_s
        self.epochs = epochs
        self.rng = np.random.default_rng(seed)

    def decide(self, rnd: int, clients: List[ClientState], history: List[RoundRecord]) -> Decision:
        # Estimate latency for all clients
        client_latencies = []
        for c in clients:
            t, _, _ = estimate_client_cost(c, model_bytes=4000, epochs=self.epochs)
            client_latencies.append((c.cid, t))

        # Sort greedily by latency ascending (fastest first)
        client_latencies.sort(key=lambda x: x[1])

        # Pack clients within deadline
        selected = []
        for cid, t in client_latencies:
            if len(selected) >= self.k:
                break
            if t <= self.deadline_s:
                selected.append(cid)

        # Fallback if deadline is too tight: take the fastest min(4, k)
        if len(selected) < 4:
            selected = [cid for cid, _ in client_latencies[:min(4, len(clients))]]

        return Decision(
            selected=sorted(selected),
            local_epochs=self.epochs,
            compress=False,
            reasoning=f"Round {rnd}: FedCS greedy deadline packing ({len(selected)} fast clients within {self.deadline_s}s)."
        )

