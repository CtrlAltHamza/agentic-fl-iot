"""Lightweight Web Application Server for Agentic FL Dashboard (Zero External Dependencies)."""
import http.server
import json
import os
import sys
import urllib.parse
from typing import Dict, Any

from . import data, env, fedavg, metrics
from .agent import AgenticFLController
from .baselines import RandomSelector, FedCSGreedySelector

WEB_DIR = os.path.join(os.path.dirname(__file__), "web")
RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "results"))


class DashboardHandler(http.server.SimpleHTTPRequestHandler):
    """Custom request handler serving static dashboard files and FL simulation API."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path.startswith("/results/figures/"):
            filename = os.path.basename(parsed.path)
            fig_path = os.path.join(RESULTS_DIR, "figures", filename)
            if os.path.exists(fig_path):
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.end_headers()
                with open(fig_path, "rb") as f:
                    self.wfile.write(f.read())
                return
            else:
                self.send_error(404, "Figure not found")
                return

        if parsed.path in ["/", "/index.html"]:
            self.path = "/index.html"
            return super().do_GET()

        return super().do_GET()

    def do_POST(self):
        if self.path == "/api/simulate":
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length)
            params = json.loads(post_data.decode("utf-8"))

            controller_type = params.get("controller", "agentic")
            rounds = int(params.get("rounds", 15))
            per_round = int(params.get("per_round", 8))
            alpha = float(params.get("alpha", 0.1))
            seed = int(params.get("seed", 42))

            en_g1 = params.get("enable_g1", True)
            en_g2 = params.get("enable_g2", True)
            en_g3 = params.get("enable_g3", True)

            # 1. Prepare data
            X, y = data.make_synthetic_har(seed=seed)
            Xtr, ytr, Xte, yte = data.train_test_split(X, y, seed=seed)
            mean, std = data.fit_standardizer(Xtr)
            Xtr, Xte = data.apply_standardizer(Xtr, mean, std), data.apply_standardizer(Xte, mean, std)

            parts = data.dirichlet_partition(ytr, 30, alpha, seed=seed)
            parts_labels = [ytr[idx] for idx in parts]
            clients = env.make_clients([len(p) for p in parts], parts_labels=parts_labels, seed=seed)

            # 2. Setup controller
            if controller_type == "agentic":
                ctrl = AgenticFLController(
                    k=per_round,
                    enable_resource_sensing=en_g1,
                    enable_adaptive_budget=en_g2,
                    enable_reflective_guardrail=en_g3,
                    log_trajectories=True,
                    seed=seed
                )
            elif controller_type == "fedcs":
                ctrl = FedCSGreedySelector(k=per_round, deadline_s=1.2, seed=seed)
            else:
                ctrl = RandomSelector(k=per_round, seed=seed)

            # 3. Run simulation
            _, hist = fedavg.run_fedavg(Xtr, ytr, Xte, yte, parts, clients, ctrl, rounds=rounds, seed=seed)
            summ = metrics.summarize(hist, clients=clients)

            response_payload = {
                "summary": summ,
                "history": [h.to_dict() for h in hist],
                "clients": [c.to_dict() for c in clients]
            }

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response_payload).encode("utf-8"))
            return

        self.send_error(404, "Endpoint not found")


def start_server(port: int = 8080):
    server_address = ("127.0.0.1", port)
    httpd = http.server.HTTPServer(server_address, DashboardHandler)
    print("=" * 75)
    print(f"  AGENTIC FL DASHBOARD SERVER RUNNING AT: http://127.0.0.1:{port}/  ")
    print("  Open this link in your web browser to interact with the frontend!    ")
    print("=" * 75)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        httpd.server_close()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    start_server(port)

