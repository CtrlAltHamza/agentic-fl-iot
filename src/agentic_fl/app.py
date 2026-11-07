"""Interactive CLI Application Interface for Agentic Federated Edge Learning."""
import argparse
import sys
import numpy as np

from . import data, env, fedavg, metrics
from .agent import AgenticFLController
from .baselines import RandomSelector, FedCSGreedySelector


def run_interactive_app():
    parser = argparse.ArgumentParser(
        description="Agentic Federated Edge Learning Interactive Console",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--controller", choices=["agentic", "random", "fedcs"], default="agentic",
                        help="FL Controller to execute: 'agentic' (ReAct agent), 'random' (FedAvg), 'fedcs' (Greedy)")
    parser.add_argument("--clients", type=int, default=30, help="Total simulated IoT edge devices")
    parser.add_argument("--per-round", type=int, default=8, help="Target devices selected per round")
    parser.add_argument("--rounds", type=int, default=15, help="Number of FL communication rounds")
    parser.add_argument("--alpha", type=float, default=0.1, help="Dirichlet label skew (lower = more non-IID)")
    parser.add_argument("--dataset", choices=["synthetic", "uci-har"], default="synthetic", help="Dataset to load")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--verbose", action="store_true", help="Print detailed agent thoughts and tool calls")
    args = parser.parse_args()

    print("=" * 80)
    print("   AI4015: AGENTIC FEDERATED EDGE LEARNING SYSTEM (PHASE 2 INTERACTIVE APP)   ")
    print("=" * 80)
    print(f"Controller:      {args.controller.upper()}")
    print(f"Fleet Size:      {args.clients} devices (Target: {args.per_round} per round)")
    print(f"Rounds:          {args.rounds} | Dirichlet Alpha: {args.alpha}")
    print(f"Dataset:         {args.dataset} | Random Seed: {args.seed}")
    print("-" * 80)

    # 1. Data Loading & Partitioning
    if args.dataset == "uci-har":
        split = data.load_uci_har_split()
        if split is None:
            print("[ERROR] UCI-HAR dataset not found in data/raw/UCI HAR Dataset/. Falling back to synthetic.")
            X, y = data.make_synthetic_har(seed=args.seed)
            Xtr, ytr, Xte, yte = data.train_test_split(X, y, seed=args.seed)
        else:
            Xtr, ytr, Xte, yte = (arr.copy() for arr in split)
    else:
        X, y = data.make_synthetic_har(seed=args.seed)
        Xtr, ytr, Xte, yte = data.train_test_split(X, y, seed=args.seed)

    mean, std = data.fit_standardizer(Xtr)
    Xtr = data.apply_standardizer(Xtr, mean, std)
    Xte = data.apply_standardizer(Xte, mean, std)

    parts = data.dirichlet_partition(ytr, args.clients, args.alpha, seed=args.seed)
    parts_labels = [ytr[idx] for idx in parts]
    clients = env.make_clients([len(p) for p in parts], parts_labels=parts_labels, seed=args.seed)

    # 2. Controller Initialization
    if args.controller == "agentic":
        ctrl = AgenticFLController(k=args.per_round, seed=args.seed, log_trajectories=True)
    elif args.controller == "fedcs":
        ctrl = FedCSGreedySelector(k=args.per_round, deadline_s=1.2, seed=args.seed)
    else:
        ctrl = RandomSelector(k=args.per_round, seed=args.seed)

    print(f"\n[INIT] Fleet initialized with {len(clients)} IoT devices.")
    initial_batteries = [c.battery for c in clients]
    print(f"       Initial Battery Mean: {np.mean(initial_batteries):.2f} (Min: {np.min(initial_batteries):.2f})")
    print(f"       Starting FL Training Loop across {args.rounds} rounds...\n")

    # 3. Execution Loop
    for r in range(1, args.rounds + 1):
        # We step round by round to show live output
        pass

    # Run full loop
    _, hist = fedavg.run_fedavg(Xtr, ytr, Xte, yte, parts, clients, ctrl, rounds=args.rounds, seed=args.seed)

    # Print Round Progress
    for h in hist:
        print(f"Round {h.round:02d} | Acc: {h.accuracy*100:5.2f}% | Loss: {h.loss:5.3f} | "
              f"Time: {h.round_time_s:5.2f}s | Energy: {h.energy_j:5.1f}J | "
              f"Drops: {h.n_dropped}/{h.n_selected} | Jain's: {h.fairness_index:.3f}")
        if args.verbose and h.trajectory:
            print("   [Agent Reasoning Trajectory]")
            for th in h.trajectory.get("thoughts", []):
                print(f"     -> {th}")

    # 4. Final Summary
    summ = metrics.summarize(hist, clients=clients, target=0.5)
    print("\n" + "=" * 80)
    print("                              FINAL SUMMARY RESULTS                           ")
    print("=" * 80)
    print(f"Final Test Accuracy:        {summ['final_accuracy']*100:.2f}% (Best: {summ['best_accuracy']*100:.2f}%)")
    print(f"Final Test Loss:            {summ['final_loss']:.4f}")
    print(f"Rounds to 50% Target:       {summ['rounds_to_target']}")
    print(f"Total Cumulative Energy:    {summ['total_energy_j']:.2f} Joules")
    print(f"Total Communication Data:   {summ['total_comm_mb']:.3f} MB")
    print(f"Total Dropped Updates:      {summ['total_dropped_updates']} ({summ['dropped_update_ratio']*100:.1f}%)")
    print(f"Jain's Fairness Index:      {summ['jains_fairness_index']:.3f} (1.0 = perfect fairness)")
    print(f"Exhausted Devices:          {summ['exhausted_devices']} / {args.clients}")
    print(f"Mean Remaining Battery:     {summ['mean_remaining_battery']*100:.1f}%")
    print("=" * 80)


if __name__ == "__main__":
    run_interactive_app()

