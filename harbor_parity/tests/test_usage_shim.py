import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from harness import UPSTREAM

SHIM = UPSTREAM / "harbor_parity" / "usage_shim.py"


class UsageOpenAI(BaseHTTPRequestHandler):
    count = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        system = body["messages"][0]["content"]
        UsageOpenAI.count += 1
        if system.startswith("You are a doctor"):
            content = "What brings you in?" if "You have asked 0 questions" in system else "DIAGNOSIS READY: Myasthenia gravis"
        elif system.startswith("You are responsible"):
            content = "Yes"
        else:
            content = "I see double."
        payload = json.dumps(
            {
                "id": "x",
                "object": "chat.completion",
                "model": "gpt-4o-mini-2024-07-18",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def test_usage_shim_logs_every_call_without_changing_the_run(tmp_path):
    server = HTTPServer(("127.0.0.1", 0), UsageOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    usage = tmp_path / "usage.jsonl"
    results = tmp_path / "results.jsonl"
    env = {
        **os.environ,
        "OPENAI_API_KEY": "sk-local-test",
        "OPENAI_API_BASE": f"http://127.0.0.1:{server.server_port}/v1",
        "AGENTCLINIC_USAGE_LOG": str(usage),
    }
    try:
        out = subprocess.run(
            [sys.executable, str(SHIM), "agentclinic.py", "--doctor_llm", "gpt-4o-mini", "--patient_llm", "gpt-4o-mini",
             "--measurement_llm", "gpt-4o-mini", "--moderator_llm", "gpt-4o-mini", "--agent_dataset", "MedQA_Ext",
             "--scenario_ids", "6", "--results_file", str(results)],
            cwd=UPSTREAM, env=env, capture_output=True, text=True, timeout=120,
        )
    finally:
        server.shutdown()
    assert out.returncode == 0, out.stderr[-500:]
    calls = [json.loads(line) for line in usage.read_text().splitlines()]
    assert len(calls) == UsageOpenAI.count == 4
    assert [c["role"] for c in calls] == ["doctor", "patient", "doctor", "moderator"]
    assert all(c["ok"] and c["served_model"] == "gpt-4o-mini-2024-07-18" and c["prompt_tokens"] == 7 and c["completion_tokens"] == 3 for c in calls)
    assert json.loads(results.read_text())["correct"] is True
    assert "sk-local-test" not in usage.read_text()
