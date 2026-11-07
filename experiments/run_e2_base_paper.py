"""Experiment E2: Base Paper Heuristic (FedCS - Nishio & Yonetani 2019)."""
import argparse
import json
import os
import numpy as np

from src.agentic_fl import data, env, fedavg, metrics
from src.agentic_fl.baselines import FedCSGreedySelector


def run_e2(clients=30, per_round=8, rounds=60, alpha=0.1, seeds=3, target=0.5, dataset="synthetic"):
    print("=" * 70)
    print("Running Experiment E2: Base Paper (FedCS - Nishio & Yonetani 2019)")
    print("=" * 70)

    raw_split = data.load_uci_har_split() if dataset == "uci-har" else None
    if dataset == "synthetic":
        X, y = data.make_synthetic_har(seed=0)

    runs = []
    for s in range(seeds):
        if dataset == "uci-har":
            Xtr, ytr, Xte, yte = (arr.copy() for arr in raw_split)
        else:
            Xtr, ytr, Xte, yte = data.train_test_split(X, y, seed=s)

        mean, std = data.fit_standardizer(Xtr)
        Xtr = data.apply_standardizer(Xtr, mean, std)
        Xte = data.apply_standardizer(Xte, mean, std)

        parts = data.dirichlet_partition(ytr, clients, alpha, seed=s)
        parts_labels = [ytr[idx] for idx in parts]
        client_list = env.make_clients([len(p) for p in parts], parts_labels=parts_labels, seed=s)

        ctrl = FedCSGreedySelector(k=per_round, deadline_s=1.2, epochs=1, seed=s)
        _, hist = fedavg.run_fedavg(Xtr, ytr, Xte, yte, parts, client_list, ctrl, rounds=rounds, seed=s)

        summ = metrics.summarize(hist, clients=client_list, target=target)
        summ["seed"] = s
        runs.append({"summary": summ, "rounds": [h.to_dict() for h in hist]})
        print(f"Seed {s}: Acc={summ['final_accuracy']:.3f} | Comm={summ['total_comm_mb']:.2f}MB | "
              f"Energy={summ['total_energy_j']:.0f}J | Drops={summ['total_dropped_updates']} | "
              f"Jain's={summ['jains_fairness_index']:.3f}")

    keys = ["final_accuracy", "best_accuracy", "total_comm_mb", "total_energy_j",
            "total_sim_time_s", "total_dropped_updates", "jains_fairness_index", "exhausted_devices"]
    agg = {k: {"mean": float(np.mean([r["summary"][k] for r in runs])),
               "std": float(np.std([r["summary"][k] for r in runs]))} for k in keys}

    os.makedirs("results", exist_ok=True)
    out_file = "results/e2_base_paper.json"
    with open(out_file, "w") as f:
        json.dump({"config": {"clients": clients, "per_round": per_round, "rounds": rounds,
                              "alpha": alpha, "seeds": seeds, "target": target, "dataset": dataset},
                   "aggregate": agg, "runs": runs}, f, indent=2)

    print("\nE2 Aggregate Summary (Mean +- Std):")
    for k, v in agg.items():
        print(f"  {k}: {v['mean']:.4f} +- {v['std']:.4f}")
    return agg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=60)
    args = ap.parse_args()
    run_e2(seeds=args.seeds, rounds=args.rounds)

