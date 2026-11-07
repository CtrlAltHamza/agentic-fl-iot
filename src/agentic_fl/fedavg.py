"""Federated Averaging (FedAvg) core training loop supporting agentic and baseline controllers."""
from typing import List, Tuple, Any
import numpy as np

from .env import simulate_client_round
from .model import SoftmaxModel
from .state import Decision, RoundRecord, ClientState
from .metrics import compute_jains_fairness_index
from .baselines import RandomSelector  # re-export for backwards compatibility


def run_fedavg(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    yte: np.ndarray,
    parts: List[np.ndarray],
    clients: List[ClientState],
    controller: Any,
    rounds: int = 40,
    lr: float = 0.1,
    seed: int = 0
) -> Tuple[SoftmaxModel, List[RoundRecord]]:
    """Runs Federated Averaging across rounds using the provided controller."""
    n_feat = Xtr.shape[1]
    n_cls = int(max(ytr.max(), yte.max())) + 1
    glob = SoftmaxModel(n_feat, n_cls, seed)
    rng = np.random.default_rng(seed + 1)
    history: List[RoundRecord] = []

    for r in range(1, rounds + 1):
        d = controller.decide(r, clients, history)
        updates, weights, times, energy, comm, dropped = [], [], [], 0.0, 0.0, 0

        for cid in d.selected:
            c = clients[cid]
            c.last_selected_round = r
            epochs = d.get_epochs(cid)
            compress = getattr(d, "compress", False)

            drop, t, e, b = simulate_client_round(c, glob.n_bytes(), epochs, rng, compress=compress)
            energy += e
            times.append(t)

            if drop or len(parts[cid]) == 0:
                dropped += 1
                continue

            local = SoftmaxModel(n_feat, n_cls)
            local.set(glob.get())
            idx = parts[cid]
            local.train_local(Xtr[idx], ytr[idx], epochs=epochs, lr=lr, seed=seed + r + cid)
            updates.append(local.get())
            weights.append(len(idx))
            comm += b

        if updates:
            w = np.array(weights, dtype=np.float32) / sum(weights)
            glob.set([sum(wi * u[k] for wi, u in zip(w, updates)) for k in range(2)])

        loss, acc = glob.loss_acc(Xte, yte)
        fairness = compute_jains_fairness_index([c.total_participations for c in clients])

        traj_dict = None
        if hasattr(controller, "trajectories") and controller.trajectories:
            traj_dict = controller.trajectories[-1].to_dict()

        history.append(RoundRecord(
            round=r,
            accuracy=acc,
            loss=loss,
            comm_mb=comm / 1e6,
            energy_j=energy,
            round_time_s=max(times) if times else 0.0,
            n_selected=len(d.selected),
            n_dropped=dropped,
            selected=d.selected,
            client_epochs=d.client_epochs,
            fairness_index=fairness,
            trajectory=traj_dict
        ))

    return glob, history
