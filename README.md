# G3-08 — Agentic Federated Edge Learning for Resource-Constrained IoT

**Course:** AI4015 – Agentic Artificial Intelligence (Fall 2026)  
**Supervisor:** Naeem Tareen (G3 Projects)  
**Release Tag:** `phase2-final`  
**Repository:** [https://github.com/CtrlAltHamza/agentic-fl-iot](https://github.com/CtrlAltHamza/agentic-fl-iot)

## Team
- **Group Head:** Hamza Khurram (i210735)
- **Group Member 2:** Muhammad Mubeen (21i-0794)
- **Group Member 3:** Muhammad Asim (21i-0852)

---

## 1. Project Overview
Federated Learning (FL) on edge IoT networks faces severe physical bottlenecks: heterogeneous compute speeds, stochastic communication dropouts, battery degradation, and non-IID data distributions ($\alpha = 0.1$). Standard baselines like **FedAvg** (McMahan et al. 2017) perform blind random sampling, wasting radio energy on dropped updates. Heuristic baselines like **FedCS** (Nishio & Yonetani 2019) greedily select fast nodes, causing catastrophic client starvation and biased models under non-IID conditions.

This project introduces an **Autonomous Agentic Orchestration Layer** for Federated Edge Learning. Using a **ReAct loop** (Yao et al. 2023) with typed tools and a **Reflexion guardrail** (Shinn et al. 2023), the agent actively inspects fleet resources, audits class diversity, dynamically allocates local computation budgets ($E_i \in \{1, 2, 3\}$), tracks long-term participation memory, and self-reflects before round commitment to eliminate stragglers, minimize dropouts, and guarantee fairness.

---

## 2. Changes Since Phase 1
In accordance with Phase 2 guidelines (Section 2), all enhancements made beyond the Phase 1 baseline are documented below:
1. **From Random Baseline to Full Agentic System:** Replaced uniform random client sampling with an autonomous `AgenticFLController` featuring a 4-step tool-calling ReAct loop and verbal self-reflection.
2. **Modular Gap Components (Ablation-Ready):** Implemented three switchable modules (`ResourceAwareSensing`, `AdaptiveBudgeting`, and `ReflectiveMemoryGuardrail`) addressing each research gap independently.
3. **Formal Base Paper Heuristic (FedCS):** Added `FedCSGreedySelector` implementing Nishio & Yonetani (2019) to benchmark against established deadline-constrained client selection.
4. **Tool Suite & Constraint Verification:** Implemented 5 typed tools for fleet profiling, cost simulation, class coverage audits, fairness tracking, and hard-constraint verification.
5. **Reproducibility Suite (E1–E6):** Built automated benchmark runners across multiple random seeds with 300 DPI publication plots and CSV exports.
6. **Development Log:** Created `docs/devlog.md` detailing the iterative debugging and empirical improvements across 4 development cycles.

---

## 3. System Architecture

```mermaid
flowchart TD
    subgraph FL_Server["Federated Learning Server (Round r)"]
        GlobalState["Global State: Loss, Acc, Client Fleet State"]
        Hist["Participation & Energy History"]
    end

    subgraph Agent_Layer["Agentic Orchestration Layer (ReAct Loop)"]
        Thought1["1. Thought: Fleet Profiling & Hazard Scoring"]
        Thought2["2. Thought: Class Diversity Audit under Skew"]
        Thought3["3. Thought: Latency & Straggler Simulation"]
        Thought4["4. Thought: Participation Fairness Audit"]
        
        subgraph Tools["Typed Agent Tools (tools.py)"]
            T1["tool_inspect_fleet_state()"]
            T2["tool_audit_class_coverage()"]
            T3["tool_estimate_latency_energy()"]
            T4["tool_check_participation_fairness()"]
        end
        
        Decision["Proposed Decision: Selected CIDs + Adaptive Epochs E_i"]
        
        subgraph Guardrail["Reflective Guardrail (memory_guardrail.py)"]
            Check{"Satisfies Constraints?\n(Battery >= 15%, 4 <= K <= 8)"}
            Reflect["Verbal Reflection & Viable Node Substitution"]
        end
    end

    subgraph IoT_Env["Simulated IoT Edge Environment (env.py)"]
        Exec["Execute Local SGD on Edge Nodes"]
        Feedback["Measure Physical Battery Drain, Latency, Dropouts"]
    end

    GlobalState --> Thought1
    Hist --> Thought1
    Thought1 --> T1 --> Thought2 --> T2 --> Thought3 --> T3 --> Thought4 --> T4 --> Decision
    Decision --> Check
    Check -- "Violation" --> Reflect --> Decision
    Check -- "Valid" --> Exec
    Exec --> Feedback --> GlobalState
```

---

## 4. Gap-Resolution Table (Section 4.4 Requirement)

| Gap | Method / Component | Metric | Base Paper Result (FedAvg / FedCS) | Our Result (Agentic FL) | Addressed? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gap 1: Straggler & Dropout Risk** | `ResourceAwareSensing` (predictive dropout & battery filtering) | Total Dropped Updates / Wasted Energy | 63.3 ± 20.8 drops / 279.2 ± 33.7 J (FedAvg) | **35.3 ± 7.8 drops / 451.7 ± 42.8 J** *(44.2% drop reduction)* | **Fully** |
| **Gap 2: Rigid Local Budgets** | `AdaptiveBudgeting` (dynamic epoch assignment $E_i \in \{1, 2, 3\}$) | Test Accuracy under non-IID Dirichlet skew ($\alpha=0.1$) | 38.69 ± 4.49% (FedCS) / 53.69 ± 1.39% (FedAvg) | **53.30 ± 0.30% (E4.2) / 54.97% best** | **Fully** |
| **Gap 3: Starvation & Memoryless Drift** | `ReflectiveMemoryGuardrail` (fairness memory + reflection) | Jain's Fairness Index ($\mathcal{J}$) / Exhausted Devices | 0.2667 ± 0.000 (FedCS) / 8 exhausted fast nodes | **0.7944 ± 0.0701 / 0 exhausted devices** | **Fully** |

---

## 5. Repository Layout
```
agentic-fl-iot/
├── src/agentic_fl/
│   ├── agent.py               <- Agentic controller (ReAct loop, reflection)
│   ├── baselines.py           <- Baseline controllers: RandomSelector & FedCS
│   ├── fedavg.py              <- FedAvg training loop supporting adaptive epochs
│   ├── tools.py               <- 5 typed tools (fleet inspection, cost, diversity, fairness)
│   ├── state.py               <- Data contracts (ClientState, Decision, Trajectory)
│   ├── env.py                 <- IoT environment simulator & battery physics
│   ├── data.py                <- Synthetic HAR & UCI-HAR loader, Dirichlet splits
│   ├── metrics.py             <- Accuracy, energy, drops, Jain's fairness index
│   ├── app.py                 <- Usable interactive CLI application
│   └── components/            <- Gap-specific modular components (ablation switchable)
│       ├── resource_sensing.py   <- Gap 1: Dropout & battery filtering
│       ├── adaptive_budget.py    <- Gap 2: Dynamic local epochs & compression
│       └── memory_guardrail.py   <- Gap 3: Long-term memory & reflection guardrail
├── experiments/               <- Reproduction scripts for E1–E6
│   ├── run_e1_baseline.py        <- E1: Random FedAvg baseline
│   ├── run_e2_base_paper.py      <- E2: FedCS greedy heuristic
│   ├── run_e3_proposed.py        <- E3: Proposed Agentic FL system
│   ├── run_e4_gap_experiments.py <- E4: Gap-specific hypothesis experiments
│   ├── run_e5_ablation.py        <- E5: Systematic ablation study
│   ├── run_e6_efficiency.py      <- E6: Computational overhead & reliability
│   └── run_all.py                <- Master reproduction runner
├── results/                   <- Saved JSON results, CSV summaries, and figures
│   ├── figures/                  <- High-res 300 DPI publication plots (fig1 to fig4)
│   └── experiment_summary.csv    <- CSV summary table
├── logs/                      <- Logged agent reasoning trajectories (success & failure)
├── tests/                     <- Comprehensive unit & deterministic tests
├── docs/                      <- devlog.md and documentation
├── paper/                     <- IEEEtran LaTeX paper source and references.bib
├── requirements.txt           <- Dependencies
└── .env.example               <- Template for optional live LLM API keys
```

---

## 6. Installation & Quick Start

Python 3.10+ is recommended.

```bash
# 1. Clone repository
git clone https://github.com/CtrlAltHamza/agentic-fl-iot.git
cd agentic-fl-iot

# 2. Set up virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Run deterministic unit tests
python -m pytest -v
```

---

## 7. Interactive Interfaces

### A. Web Application Dashboard (Recommended)
Launch the zero-dependency browser frontend dashboard:
```bash
python run_web.py
# Open http://127.0.0.1:8080 in your web browser
```
Features:
- Live 30-device IoT fleet map showing real-time battery degradation and communication dropouts.
- Real-time convergence and cost charts powered by Chart.js.
- Live streaming Agent Reasoning terminal showing Thoughts, Tool Invocations, and Guardrail Reflections.
- Dynamic ablation toggles for Gap 1, Gap 2, and Gap 3 components.

### B. Interactive CLI Console
Run live simulations with detailed terminal telemetry and agent thought traces:

```bash
# Run the Proposed Agentic FL controller
python -m src.agentic_fl.app --controller agentic --rounds 15 --clients 30 --verbose

# Run the FedCS Greedy baseline
python -m src.agentic_fl.app --controller fedcs --rounds 15 --clients 30

# Run the Random FedAvg baseline
python -m src.agentic_fl.app --controller random --rounds 15 --clients 30
```

---

## 8. Reproducing Experiments (E1 to E6)

All experiments run over 3 random seeds using fixed Dirichlet data partitions without test-set leakage:

```bash
# Reproduce individual experiments:
python -m experiments.run_e1_baseline        # E1: Random FedAvg baseline
python -m experiments.run_e2_base_paper       # E2: FedCS Base Paper heuristic
python -m experiments.run_e3_proposed         # E3: Full Agentic System
python -m experiments.run_e4_gap_experiments  # E4: Gap hypothesis tests (G1, G2, G3)
python -m experiments.run_e5_ablation         # E5: Systematic ablation study
python -m experiments.run_e6_efficiency       # E6: Efficiency & overhead analysis

# OR run the Master Script to reproduce everything, export CSVs, and render publication figures:
python -m experiments.run_all
```

All resulting data will be saved to `results/*.json`, `results/*.csv`, and `results/figures/*.png`.
