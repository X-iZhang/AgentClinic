import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from harness import UPSTREAM

PYTHON = Path(sys.executable)


class FakeOpenAI(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        system = body["messages"][0]["content"]
        FakeOpenAI.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "model": body["model"], "temperature": body.get("temperature"), "max_tokens": body.get("max_tokens")})
        if system.startswith("You are a doctor"):
            content = "What brings you in?" if "You have asked 0 questions" in system else "DIAGNOSIS READY: Myasthenia gravis"
        elif system.startswith("You are responsible"):
            content = "Yes"
        else:
            content = "I see double."
        payload = json.dumps({"id": "x", "object": "chat.completion", "model": "gpt-4o-mini-2024-07-18", "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def test_fork_cli_end_to_end_against_a_local_endpoint(tmp_path):
    server = HTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    results = tmp_path / "results.jsonl"
    env = {**os.environ, "OPENAI_API_KEY": "sk-local-test", "OPENAI_API_BASE": f"http://127.0.0.1:{server.server_port}/v1"}
    try:
        out = subprocess.run(
            [str(PYTHON), "agentclinic.py", "--doctor_llm", "gpt-4o-mini", "--patient_llm", "gpt-4o-mini", "--measurement_llm", "gpt-4o-mini",
             "--moderator_llm", "gpt-4o-mini", "--agent_dataset", "MedQA_Ext", "--scenario_ids", "6,7", "--results_file", str(results)],
            cwd=UPSTREAM, env=env, capture_output=True, text=True, timeout=120,
        )
    finally:
        server.shutdown()
    assert out.returncode == 0, out.stderr[-500:]
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    assert [r["scenario_id"] for r in rows] == [6, 7]
    assert all(r["correct"] and r["turns"] == 2 and r["served_models"] == ["gpt-4o-mini-2024-07-18"] for r in rows)
    assert {(s["path"], s["auth"], s["model"], s["temperature"], s["max_tokens"]) for s in FakeOpenAI.seen} == {
        ("/v1/chat/completions", "Bearer sk-local-test", "gpt-4o-mini", 0.05, 200)
    }
    assert "sk-local-test" not in out.stdout + out.stderr
