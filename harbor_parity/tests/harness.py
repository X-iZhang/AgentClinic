import os
import subprocess
import sys
import types
import warnings
from pathlib import Path

UPSTREAM = Path(__file__).resolve().parents[2]
BASE_COMMIT = "b6fbe22"
ROLES = (
    ("You are a doctor", "doctor"),
    ("You are a patient", "patient"),
    ("You are an measurement reader", "measurement"),
    ("You are responsible for determining", "moderator"),
)


def source(kind: str) -> str:
    if kind == "original":
        return subprocess.run(["git", "-C", str(UPSTREAM), "show", f"{BASE_COMMIT}:agentclinic.py"], capture_output=True, text=True, check=True).stdout
    return (UPSTREAM / "agentclinic.py").read_text()


class Transport:
    def __init__(self, doctor_script, moderator_reply="Yes", served="gpt-4o-mini-2024-07-18"):
        self.doctor_script = list(doctor_script)
        self.moderator_reply = moderator_reply
        self.served = served
        self.counts = {"patient": 0, "measurement": 0}
        self.calls = []

    def create(self, model, messages, temperature=None, max_tokens=None, **kwargs):
        system, user = messages[0]["content"], messages[1]["content"]
        role = next(r for prefix, r in ROLES if system.startswith(prefix))
        if role == "doctor":
            content = self.doctor_script.pop(0)
        elif role == "moderator":
            content = self.moderator_reply
        else:
            self.counts[role] += 1
            content = f"Patient reply {self.counts[role]}." if role == "patient" else f"RESULTS: finding {self.counts[role]}"
        self.calls.append({"role": role, "system": system, "prompt": user, "model": model, "temperature": temperature, "max_tokens": max_tokens})
        return {"model": self.served, "choices": [{"message": {"content": content}}]}


def load(kind: str, transport: Transport) -> dict:
    stubs = {name: types.ModuleType(name) for name in ("anthropic", "openai", "replicate", "transformers")}
    stubs["transformers"].pipeline = lambda *a, **k: None
    stubs["openai"].ChatCompletion = types.SimpleNamespace(create=transport.create)
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        ns = {"__name__": f"agentclinic_{kind}"}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            exec(compile(source(kind), "agentclinic.py", "exec"), ns)
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    ns["time"] = types.SimpleNamespace(sleep=lambda *_: None)
    return ns


def run_main(ns: dict, workdir: Path, data: Path, **kwargs):
    (workdir / "agentclinic_medqa_extended.jsonl").write_text(data.read_text())
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        ns["main"]("k", None, "llm", "None", "None", "gpt-4o-mini", "gpt-4o-mini", "gpt-4o-mini", "gpt-4o-mini", kwargs.pop("num_scenarios", 1), "MedQA_Ext", False, 20, **kwargs)
    finally:
        os.chdir(cwd)
    return ns
