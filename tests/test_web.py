"""Smoke test for web application dashboard and API."""
import json
import threading
import http.client
import time
from src.agentic_fl.web_app import start_server, DashboardHandler
import http.server


def test_web_app_endpoints():
    server = http.server.HTTPServer(("127.0.0.1", 8999), DashboardHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.2)

    # 1. Test GET /
    conn = http.client.HTTPConnection("127.0.0.1", 8999)
    conn.request("GET", "/")
    res = conn.getresponse()
    assert res.status == 200
    html = res.read().decode("utf-8")
    assert "Agentic FL for Resource-Constrained IoT" in html

    # 2. Test POST /api/simulate
    payload = json.dumps({"controller": "agentic", "rounds": 2, "per_round": 4, "alpha": 0.5})
    conn.request("POST", "/api/simulate", body=payload, headers={"Content-Type": "application/json"})
    res2 = conn.getresponse()
    assert res2.status == 200
    data = json.loads(res2.read().decode("utf-8"))
    assert "history" in data
    assert len(data["history"]) == 2
    assert "summary" in data
    assert "clients" in data

    server.shutdown()

