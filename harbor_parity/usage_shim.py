import json
import os
import re
import runpy
import sys
import time
from pathlib import Path

import openai

ROLES = (
    ("You are a doctor", "doctor"),
    ("You are a patient", "patient"),
    ("You are an measurement reader", "measurement"),
    ("You are responsible for determining", "moderator"),
)
SECRET = re.compile(r"sk-[A-Za-z0-9_\-\*]+")


def role_of(messages) -> str:
    system = messages[0].get("content", "") if messages else ""
    if not isinstance(system, str):
        return "other"
    return next((name for prefix, name in ROLES if system.startswith(prefix)), "other")


def install(log_path: Path) -> None:
    original = openai.ChatCompletion.create
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def write(record: dict) -> None:
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def create(*args, **kwargs):
        started = time.time()
        record = {"role": role_of(kwargs.get("messages") or []), "requested_model": kwargs.get("model"), "started": started}
        try:
            response = original(*args, **kwargs)
        except Exception as exc:
            record.update({"ok": False, "error": SECRET.sub("sk-REDACTED", f"{type(exc).__name__}: {exc}")[:400], "elapsed": time.time() - started})
            write(record)
            raise
        usage = response.get("usage") or {}
        choice = (response.get("choices") or [{}])[0]
        record.update(
            {
                "ok": True,
                "served_model": response.get("model"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "finish_reason": choice.get("finish_reason"),
                "elapsed": time.time() - started,
            }
        )
        write(record)
        return response

    openai.ChatCompletion.create = create


def main() -> None:
    install(Path(os.environ["AGENTCLINIC_USAGE_LOG"]).resolve())
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script)] + sys.argv[2:]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
