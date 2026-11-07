"""Master reproduction runner: Executes E1 to E6, exports CSVs, and generates paper figures."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.run_e1_baseline import run_e1
from experiments.run_e2_base_paper import run_e2
from experiments.run_e3_proposed import run_e3
from experiments.run_e4_gap_experiments import run_e4
from experiments.run_e5_ablation import run_e5
from experiments.run_e6_efficiency import run_e6


def generate_figures():
    os.makedirs("results/figures", exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. Load E1, E2, E3 data
    with open("results/e1_baseline.json") as f:
        e1 = json.load(f)
    with open("results/e2_base_paper.json") as f:
        e2 = json.load(f)
    with open("results/e3_proposed.json") as f:
        e3 = json.load(f)

    # ------------------------------------------------------------------
    # Figure 1: Convergence Curves (Test Accuracy over Rounds)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    for data_dict, label, color, ls in [
        (e1, "FedAvg (Random Baseline)", "#7f7f7f", ":"),
        (e2, "FedCS (Nishio & Yonetani)", "#d62728", "--"),
        (e3, "Agentic FL (Proposed)", "#1f77b4", "-"),
    ]:
        accs = np.array([[r["accuracy"] for r in run["rounds"]] for run in data_dict["runs"]])
        mean_acc = accs.mean(axis=0) * 100.0
        std_acc = accs.std(axis=0) * 100.0
        rounds = np.arange(1, len(mean_acc) + 1)
        ax.plot(rounds, mean_acc, label=label, color=color, linestyle=ls, linewidth=2)
        ax.fill_between(rounds, mean_acc - std_acc, mean_acc + std_acc, color=color, alpha=0.15)

    ax.axhline(50.0, color="gray", linestyle="--", alpha=0.6, label="Target Accuracy (50%)")
    ax.set_xlabel("Communication Round", fontsize=11, fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title("Convergence Under Non-IID Skew (α=0.1)", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig("results/figures/fig1_convergence_curves.png")
    plt.close()

    # ------------------------------------------------------------------
    # Figure 2: Dropped Updates & Energy Trade-off
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.8), dpi=300)
    controllers = ["FedAvg\n(Baseline)", "FedCS\n(Heuristic)", "Agentic FL\n(Proposed)"]
    drops = [e1["aggregate"]["total_dropped_updates"]["mean"],
             e2["aggregate"]["total_dropped_updates"]["mean"],
             e3["aggregate"]["total_dropped_updates"]["mean"]]
    drop_errs = [e1["aggregate"]["total_dropped_updates"]["std"],
                 e2["aggregate"]["total_dropped_updates"]["std"],
                 e3["aggregate"]["total_dropped_updates"]["std"]]

    energies = [e1["aggregate"]["total_energy_j"]["mean"],
                e2["aggregate"]["total_energy_j"]["mean"],
                e3["aggregate"]["total_energy_j"]["mean"]]
    energy_errs = [e1["aggregate"]["total_energy_j"]["std"],
                   e2["aggregate"]["total_energy_j"]["std"],
                   e3["aggregate"]["total_energy_j"]["std"]]

    colors = ["#7f7f7f", "#d62728", "#2ca02c"]
    ax1.bar(controllers, drops, yerr=drop_errs, capsize=4, color=colors, alpha=0.85)
    ax1.set_ylabel("Total Dropped Updates", fontsize=10, fontweight="bold")
    ax1.set_title("Update Reliability", fontsize=11, fontweight="bold")

    ax2.bar(controllers, energies, yerr=energy_errs, capsize=4, color=colors, alpha=0.85)
    ax2.set_ylabel("Total Energy (Joules)", fontsize=10, fontweight="bold")
    ax2.set_title("Energy Consumption", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig("results/figures/fig2_energy_dropped_tradeoff.png")
    plt.close()

    # ------------------------------------------------------------------
    # Figure 3: Ablation Study Comparison
    # ------------------------------------------------------------------
    with open("results/e5_ablation.json") as f:
        e5 = json.load(f)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
    configs = list(e5.keys())
    acc_means = [e5[k]["final_accuracy"]["mean"] * 100.0 for k in configs]
    acc_stds = [e5[k]["final_accuracy"]["std"] * 100.0 for k in configs]
    x = np.arange(len(configs))

    bars = ax.barh(x, acc_means, xerr=acc_stds, capsize=4, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"], alpha=0.85)
    ax.set_yticks(x)
    ax.set_yticklabels(configs, fontsize=9)
    ax.invert_yaxis()  # top-down
    ax.set_xlabel("Final Test Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title("Ablation Study: Component Impact", fontsize=12, fontweight="bold")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 1.0, bar.get_y() + bar.get_height()/2, f"{w:.1f}%", va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, 75)
    plt.tight_layout()
    plt.savefig("results/figures/fig3_ablation_study.png")
    plt.close()

    # ------------------------------------------------------------------
    # Figure 4: Participation Distribution & Fairness (Jain's Index)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 3.8), dpi=300)
    ctrl_names = ["FedAvg\n(Random)", "FedCS\n(Heuristic)", "Agentic FL\n(Proposed)"]
    jains = [e1["aggregate"]["jains_fairness_index"]["mean"],
             e2["aggregate"]["jains_fairness_index"]["mean"],
             e3["aggregate"]["jains_fairness_index"]["mean"]]
    jain_stds = [e1["aggregate"]["jains_fairness_index"]["std"],
                 e2["aggregate"]["jains_fairness_index"]["std"],
                 e3["aggregate"]["jains_fairness_index"]["std"]]

    ax.bar(ctrl_names, jains, yerr=jain_stds, capsize=4, color=["#7f7f7f", "#d62728", "#1f77b4"], alpha=0.85)
    ax.set_ylim(0, 1.1)
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.5, label="Optimal Fairness (1.0)")
    ax.set_ylabel("Jain's Fairness Index", fontsize=10, fontweight="bold")
    ax.set_title("Long-Term Client Participation Fairness", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("results/figures/fig4_jains_fairness_distribution.png")
    plt.close()

    print("[SUCCESS] All publication figures generated in results/figures/.")


def export_csv_summaries():
    with open("results/e1_baseline.json") as f:
        e1 = json.load(f)
    with open("results/e2_base_paper.json") as f:
        e2 = json.load(f)
    with open("results/e3_proposed.json") as f:
        e3 = json.load(f)

    csv_path = "results/experiment_summary.csv"
    with open(csv_path, "w") as f:
        f.write("System,Accuracy_Mean,Accuracy_Std,Comm_MB_Mean,Energy_J_Mean,Energy_J_Std,Drops_Mean,Jains_Index_Mean\n")
        f.write(f"FedAvg (Baseline),{e1['aggregate']['final_accuracy']['mean']:.4f},{e1['aggregate']['final_accuracy']['std']:.4f},"
                f"{e1['aggregate']['total_comm_mb']['mean']:.4f},{e1['aggregate']['total_energy_j']['mean']:.2f},"
                f"{e1['aggregate']['total_energy_j']['std']:.2f},{e1['aggregate']['total_dropped_updates']['mean']:.1f},"
                f"{e1['aggregate']['jains_fairness_index']['mean']:.3f}\n")
        f.write(f"FedCS (Base Paper),{e2['aggregate']['final_accuracy']['mean']:.4f},{e2['aggregate']['final_accuracy']['std']:.4f},"
                f"{e2['aggregate']['total_comm_mb']['mean']:.4f},{e2['aggregate']['total_energy_j']['mean']:.2f},"
                f"{e2['aggregate']['total_energy_j']['std']:.2f},{e2['aggregate']['total_dropped_updates']['mean']:.1f},"
                f"{e2['aggregate']['jains_fairness_index']['mean']:.3f}\n")
        f.write(f"Agentic FL (Proposed),{e3['aggregate']['final_accuracy']['mean']:.4f},{e3['aggregate']['final_accuracy']['std']:.4f},"
                f"{e3['aggregate']['total_comm_mb']['mean']:.4f},{e3['aggregate']['total_energy_j']['mean']:.2f},"
                f"{e3['aggregate']['total_energy_j']['std']:.2f},{e3['aggregate']['total_dropped_updates']['mean']:.1f},"
                f"{e3['aggregate']['jains_fairness_index']['mean']:.3f}\n")

    print(f"[SUCCESS] CSV summary exported to {csv_path}.")


def main():
    print("=" * 80)
    print("AI4015: EXECUTING FULL REPRODUCIBILITY SUITE (E1 - E6)")
    print("=" * 80)

    # Execute all experiments
    run_e1(seeds=3, rounds=50)
    run_e2(seeds=3, rounds=50)
    run_e3(seeds=3, rounds=50)
    run_e4(seeds=3, rounds=35)
    run_e5(seeds=3, rounds=35)
    run_e6(seeds=3, rounds=30)

    # Export figures and CSV tables
    generate_figures()
    export_csv_summaries()

    print("\n" + "=" * 80)
    print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY. ARTIFACTS SAVED IN results/ AND logs/")
    print("=" * 80)


if __name__ == "__main__":
    main()

