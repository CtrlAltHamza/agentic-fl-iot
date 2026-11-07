"""Experiment E4: Gap-Wise Hypothesis Testing Experiments.

E4.1 (Gap 1): Dropout and wasted energy under dynamic failure environments.
E4.2 (Gap 2): Adaptive local epochs vs static E=1 under severe non-IID label skew (alpha).
E4.3 (Gap 3): Long-term participation fairness and client starvation (Jain's index over rounds).
"""
import json
import os
import numpy as np

from src.agentic_fl import data, env, fedavg, metrics
from src.agentic_fl.baselines import RandomSelector, FedCSGreedySelector
from src.agentic_fl.agent import AgenticFLController


def run_e4(rounds=40, seeds=3):
    print("=" * 70)
    print("Running Experiment E4: Gap-Wise Hypothesis Tests")
    print("=" * 70)

    X, y = data.make_synthetic_har(seed=0)
    results = {}

    # -------------------------------------------------------------
    # E4.1 (Gap 1): Wasted Energy & Drops Under Severe Dropout Hazard
    # -------------------------------------------------------------
    print("\n--- Running E4.1: Dropout Resilience & Wasted Energy (Gap 1) ---")
    g1_baseline_drops = []
    g1_proposed_drops = []
    g1_baseline_energy = []
    g1_proposed_energy = []

    for s in range(seeds):
        Xtr, ytr, Xte, yte = data.train_test_split(X, y, seed=s)
        mean, std = data.fit_standardizer(Xtr)
        Xtr, Xte = data.apply_standardizer(Xtr, mean, std), data.apply_standardizer(Xte, mean, std)
        parts = data.dirichlet_partition(ytr, 30, 0.1, seed=s)
        parts_labels = [ytr[idx] for idx in parts]

        # Test Baseline
        c_base = env.make_clients([len(p) for p in parts], parts_labels=parts_labels, seed=s)
        ctrl_base = RandomSelector(8, epochs=1, seed=s)
        _, h_base = fedavg.run_fedavg(Xtr, ytr, Xte, yte, parts, c_base, ctrl_base, rounds=rounds, seed=s)
        s_base = metrics.summarize(h_base, clients=c_base)
        g1_baseline_drops.append(s_base["total_dropped_updates"])
        g1_baseline_energy.append(s_base["total_energy_j"])

        # Test Proposed
        c_prop = env.make_clients([len(p) for p in parts], parts_labels=parts_labels, seed=s)
        ctrl_prop = AgenticFLController(k=8, enable_resource_sensing=True, enable_adaptive_budget=True,
                                        enable_reflective_guardrail=True, seed=s)
        _, h_prop = fedavg.run_fedavg(Xtr, ytr, Xte, yte, parts, c_prop, ctrl_prop, rounds=rounds, seed=s)
        s_prop = metrics.summarize(h_prop, clients=c_prop)
        g1_proposed_drops.append(s_prop["total_dropped_updates"])
        g1_proposed_energy.append(s_prop["total_energy_j"])

    results["gap_1_resilience"] = {
        "baseline_drops_mean": float(np.mean(g1_baseline_drops)),
        "baseline_drops_std": float(np.std(g1_baseline_drops)),
        "proposed_drops_mean": float(np.mean(g1_proposed_drops)),
        "proposed_drops_std": float(np.std(g1_proposed_drops)),
        "drop_reduction_pct": float(100.0 * (np.mean(g1_baseline_drops) - np.mean(g1_proposed_drops)) / max(1.0, np.mean(g1_baseline_drops))),
        "baseline_energy_mean": float(np.mean(g1_baseline_energy)),
        "proposed_energy_mean": float(np.mean(g1_proposed_energy)),
    }
    print(f"Gap 1 Result: Dropped updates reduced from {results['gap_1_resilience']['baseline_drops_mean']:.1f} to "
          f"{results['gap_1_resilience']['proposed_drops_mean']:.1f} ({results['gap_1_resilience']['drop_reduction_pct']:.1f}% reduction).")

    # -------------------------------------------------------------
    # E4.2 (Gap 2): Convergence Across Skew Levels (alpha = 0.05, 0.1, 0.3)
    # -------------------------------------------------------------
    print("\n--- Running E4.2: Adaptive Epoch Budgeting Across Dirichlet Skew (Gap 2) ---")
    alphas = [0.05, 0.1, 0.3]
    g2_results = {}
    for a in alphas:
        static_accs = []
        adaptive_accs = []
        for s in range(seeds):
            Xtr, ytr, Xte, yte = data.train_test_split(X, y, seed=s)
            mean, std = data.fit_standardizer(Xtr)
            Xtr, Xte = data.apply_standardizer(Xtr, mean, std), data.apply_standardizer(Xte, mean, std)
            parts = data.dirichlet_partition(ytr, 30, a, seed=s)
            parts_labels = [ytr[idx] for idx in parts]

            # Static E=1
            c1 = env.make_clients([len(p) for p in parts], parts_labels=parts_labels, seed=s)
            ctrl_static = AgenticFLController(k=8, enable_resource_sensing=True, enable_adaptive_budget=False,
                                              enable_reflective_guardrail=True, seed=s)
            _, h1 = fedavg.run_fedavg(Xtr, ytr, Xte, yte, parts, c1, ctrl_static, rounds=rounds, seed=s)
            static_accs.append(h1[-1].accuracy)

            # Adaptive E in {1, 2, 3}
            c2 = env.make_clients([len(p) for p in parts], parts_labels=parts_labels, seed=s)
            ctrl_adapt = AgenticFLController(k=8, enable_resource_sensing=True, enable_adaptive_budget=True,
                                             enable_reflective_guardrail=True, seed=s)
            _, h2 = fedavg.run_fedavg(Xtr, ytr, Xte, yte, parts, c2, ctrl_adapt, rounds=rounds, seed=s)
            adaptive_accs.append(h2[-1].accuracy)

        g2_results[str(a)] = {
            "static_acc_mean": float(np.mean(static_accs)),
            "adaptive_acc_mean": float(np.mean(adaptive_accs)),
            "accuracy_gain_pct": float(100.0 * (np.mean(adaptive_accs) - np.mean(static_accs)))
        }
        print(f"Alpha {a}: Static Acc = {g2_results[str(a)]['static_acc_mean']:.3f} | "
              f"Adaptive Acc = {g2_results[str(a)]['adaptive_acc_mean']:.3f} | Gain = +{g2_results[str(a)]['accuracy_gain_pct']:.2f}%")

    results["gap_2_adaptive_budgeting"] = g2_results

    # -------------------------------------------------------------
    # E4.3 (Gap 3): Long-Term Client Starvation & Jain's Fairness Index
    # -------------------------------------------------------------
    print("\n--- Running E4.3: Memory & Client Starvation (Gap 3) ---")
    fedcs_jains = []
    agent_jains = []
    fedcs_exhausted = []
    agent_exhausted = []

    for s in range(seeds):
        Xtr, ytr, Xte, yte = data.train_test_split(X, y, seed=s)
        mean, std = data.fit_standardizer(Xtr)
        Xtr, Xte = data.apply_standardizer(Xtr, mean, std), data.apply_standardizer(Xte, mean, std)
        parts = data.dirichlet_partition(ytr, 30, 0.1, seed=s)
        parts_labels = [ytr[idx] for idx in parts]

        # FedCS
        c_fedcs = env.make_clients([len(p) for p in parts], parts_labels=parts_labels, seed=s)
        ctrl_fedcs = FedCSGreedySelector(8, deadline_s=1.2, seed=s)
        _, h_fedcs = fedavg.run_fedavg(Xtr, ytr, Xte, yte, parts, c_fedcs, ctrl_fedcs, rounds=rounds, seed=s)
        s_fedcs = metrics.summarize(h_fedcs, clients=c_fedcs)
        fedcs_jains.append(s_fedcs["jains_fairness_index"])
        fedcs_exhausted.append(s_fedcs["exhausted_devices"])

        # Agent
        c_agent = env.make_clients([len(p) for p in parts], parts_labels=parts_labels, seed=s)
        ctrl_agent = AgenticFLController(k=8, enable_resource_sensing=True, enable_adaptive_budget=True,
                                         enable_reflective_guardrail=True, seed=s)
        _, h_agent = fedavg.run_fedavg(Xtr, ytr, Xte, yte, parts, c_agent, ctrl_agent, rounds=rounds, seed=s)
        s_agent = metrics.summarize(h_agent, clients=c_agent)
        agent_jains.append(s_agent["jains_fairness_index"])
        agent_exhausted.append(s_agent["exhausted_devices"])

    results["gap_3_fairness"] = {
        "fedcs_jains_mean": float(np.mean(fedcs_jains)),
        "agent_jains_mean": float(np.mean(agent_jains)),
        "fedcs_exhausted_mean": float(np.mean(fedcs_exhausted)),
        "agent_exhausted_mean": float(np.mean(agent_exhausted))
    }
    print(f"Gap 3 Result: Jain's Fairness Index improved from {results['gap_3_fairness']['fedcs_jains_mean']:.3f} (FedCS) to "
          f"{results['gap_3_fairness']['agent_jains_mean']:.3f} (Agentic FL). Exhausted devices: {results['gap_3_fairness']['agent_exhausted_mean']} vs {results['gap_3_fairness']['fedcs_exhausted_mean']}.")

    os.makedirs("results", exist_ok=True)
    with open("results/e4_gap_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    run_e4(rounds=40, seeds=3)

