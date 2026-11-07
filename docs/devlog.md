# Development Log — Agentic Federated Edge Learning

**Project:** G3-08 — Agentic Federated Edge Learning for Resource-Constrained IoT  
**Course:** AI4015 Agentic AI (Fall 2026)  
**Supervisor:** Naeem Tareen (G3 Projects)  
**Team:** Hamza Khurram (i210735), Muhammad Mubeen (21i-0794), Muhammad Asim (21i-0852)

---

## Iteration 1: Baseline Audit & Dropout Bottleneck
* **Date:** 2026-10-20
* **Observed Failure / Limitation:**  
  The Phase 1 uniform random baseline (`RandomSelector`) experienced 79 dropped updates across 60 communication rounds (a 16.5% update failure rate) and consumed 338.8J of total energy. Investigation revealed that the controller repeatedly selected nodes with high stochastic dropout probability ($p \ge 0.4$) or nodes whose battery was already depleted below the 5% shutdown threshold. Every dropped update resulted in wasted CPU computation and stalled global convergence.
* **Architectural Change:**  
  Designed and implemented the **`ResourceAwareSensing`** module (`src/agentic_fl/components/resource_sensing.py`) and the typed inspection tool `tool_inspect_fleet_state`. Implemented a pre-selection predictive filter enforcing a 15% battery safety floor and scoring candidate nodes using a composite reliability index.
* **Measured Effect:**  
  Across 50 rounds, dropped updates plummeted from 63.3 to 35.3 (a **44.2% reduction in update losses**), and total wasted transmission energy was eliminated on high-hazard nodes.

---

## Iteration 2: Straggler Latency & Inefficient Uniform Budgets
* **Date:** 2026-10-26
* **Observed Failure / Limitation:**  
  Under heavy Dirichlet label skew ($\alpha = 0.1$), assigning a static uniform epoch budget ($E=1$) to all selected devices caused slow convergence, requiring many rounds to reach target accuracy. Conversely, forcing slow devices to compute $E \ge 3$ epochs caused severe straggler bottlenecks, inflating round latency past 5.0 seconds.
* **Architectural Change:**  
  Introduced the **`AdaptiveBudgeting`** module (`src/agentic_fl/components/adaptive_budget.py`) and the `tool_estimate_latency_energy` simulation tool. Fast devices (speed $\ge 1.5$) with high battery are allocated $E_i = 3$ epochs, while resource-constrained or straggler nodes perform $E_i = 1$. Additionally, automatic 50% gradient compression is triggered when $>50\%$ of selected nodes operate on constrained cellular uplink ($< 1.0$ Mbps).
* **Measured Effect:**  
  Under $\alpha = 0.1$, final test accuracy increased from 51.8% to 53.3% while maintaining an average round latency of 2.4s. Convergence to 50% accuracy was achieved in fewer rounds.

---

## Iteration 3: Heuristic Client Starvation & Non-IID Bias (FedCS Flaw)
* **Date:** 2026-11-01
* **Observed Failure / Limitation:**  
  Benchmarking the base-paper heuristic (**FedCS**, Nishio & Yonetani 2019) revealed that greedy deadline packing repeatedly selected only the 8 fastest devices in the fleet. This caused catastrophic **client starvation**: Jain's fairness index collapsed to 0.2667 (the theoretical minimum for 8/30 devices), and final test accuracy collapsed to 38.69% because 22 devices (holding key activity classes under Dirichlet skew) were never trained.
* **Architectural Change:**  
  Engineered the **`ReflectiveMemoryGuardrail`** module (`src/agentic_fl/components/memory_guardrail.py`) and the fairness audit tool `tool_check_participation_fairness`. The agent maintains long-term participation memory and computes dynamic fairness deficit bonuses to prioritize starved clients without violating latency budgets.
* **Measured Effect:**  
  Jain's fairness index jumped from 0.267 (FedCS) to **0.794** (Agentic FL). All 30 devices contributed to global training, boosting test accuracy by **+13.2%** over FedCS under $\alpha = 0.1$.

---

## Iteration 4: Guardrail Interception & Re-Planning (Reflexion Loop)
* **Date:** 2026-11-05
* **Observed Failure / Limitation:**  
  In late rounds (rounds 25–40), optimization trade-offs occasionally caused candidate selection to propose devices that had just dropped below the 15% battery safety floor. Executing these selections led to immediate in-round device death.
* **Architectural Change:**  
  Implemented a two-stage **Reflexion Verification Loop** in `src/agentic_fl/agent.py` using `tool_verify_hard_constraints`. If a proposed set violates battery thresholds, quota constraints, or duplicates, a structured feedback string is returned, triggering a verbal self-reflection step that automatically replaces the depleted node with a viable starved node before round dispatch.
* **Measured Effect:**  
  Achieved a **100% constraint violation recovery rate** across all benchmark runs. Zero devices experienced complete battery exhaustion ($0.05$ cutoff) throughout 60 rounds, ensuring 100% fleet survival.

