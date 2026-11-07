"""Experiment E5: Systematic Ablation Study (Leave-One-Out).

Evaluates the contribution of each gap-specific component:
1. Full System (G1 + G2 + G3)
2. w/o Resource-Aware Sensing (No predictive dropout / battery filtering)
3. w/o Adaptive Budgeting (Static E=1, no compression)
4. w/o Reflective Memory Guardrail (Memoryless, no reflection / repair)
"""
import json
import os
import numpy as np

from src.agentic_fl import data, env, fedavg, metrics
from src.agentic_fl.agent import AgenticFLController


def run_e5(clients=30, per_round=8, rounds=50, alpha=0.1, seeds=3):
    print("=" * 70)
    print("Running Experiment E5: Systematic Ablation Study")
    print("=" * 70)

    X, y = data.make_synthetic_har(seed=0)
    configs = [
        ("Full Proposed System", True, True, True),
        ("w/o Resource Sensing (Gap 1)", False, True, True),
        ("w/o Adaptive Budgeting (Gap 2)", True, False, True),
        ("w/o Reflective Guardrail (Gap 3)", True, True, False),
    ]

    ablation_results = {}
    for name, en_g1, en_g2, en_g3 in configs:
        print(f"\nEvaluating Configuration: {name}")
        runs = []
        for s in range(seeds):
            Xtr, ytr, Xte, yte = data.train_test_split(X, y, seed=s)
            mean, std = data.fit_standardizer(Xtr)
            Xtr, Xte = data.apply_standardizer(Xtr, mean, std), data.apply_standardizer(Xte, mean, std)

            parts = data.dirichlet_partition(ytr, clients, alpha, seed=s)
            parts_labels = [ytr[idx] for idx in parts]
            client_list = env.make_clients([len(p) for p in parts], parts_labels=parts_labels, seed=s)

            ctrl = AgenticFLController(
                k=per_round,
                enable_resource_sensing=en_g1,
                enable_adaptive_budget=en_g2,
                enable_reflective_guardrail=en_g3,
                log_trajectories=False,
                seed=s
            )
            _, hist = fedavg.run_fedavg(Xtr, ytr, Xte, yte, parts, client_list, ctrl, rounds=rounds, seed=s)
            summ = metrics.summarize(hist, clients=client_list, target=0.5)
            runs.append(summ)

        keys = ["final_accuracy", "total_comm_mb", "total_energy_j", "total_dropped_updates", "jains_fairness_index"]
        agg = {k: {"mean": float(np.mean([r[k] for r in runs])),
                   "std": float(np.std([r[k] for r in runs]))} for k in keys}
        ablation_results[name] = agg
        print(f"  Accuracy: {agg['final_accuracy']['mean']:.3f} +- {agg['final_accuracy']['std']:.3f} | "
              f"Drops: {agg['total_dropped_updates']['mean']:.1f} | "
              f"Energy: {agg['total_energy_j']['mean']:.1f}J | "
              f"Jain's: {agg['jains_fairness_index']['mean']:.3f}")

    os.makedirs("results", exist_ok=True)
    with open("results/e5_ablation.json", "w") as f:
        json.dump(ablation_results, f, indent=2)

    return ablation_results


if __name__ == "__main__":
    run_e5(rounds=50, seeds=3)

