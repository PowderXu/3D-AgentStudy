"""Read-only Codex CLI requests for native stages that lack a Codex vision adapter."""

import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile


def run_codex(prompt, *, images=(), cwd=None, timeout=150):
    if not prompt or timeout <= 0:
        raise ValueError("A vision request needs a prompt and positive timeout")
    with tempfile.TemporaryDirectory(prefix="3dhome-codex-") as temp:
        out = Path(temp) / "answer"
        args = [
            "codex",
            "exec",
            "--ignore-user-config",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--disable",
            "shell_tool",
            "--disable",
            "unified_exec",
            "--disable",
            "apps",
            "--disable",
            "image_generation",
            "-c",
            'approval_policy="never"',
            "-c",
            'web_search="disabled"',
            "-c",
            "model_reasoning_effort="
            + json.dumps(os.environ.get("LR_CODEX_EFFORT", "high")),
            "--model",
            os.environ.get("LR_CODEX_MODEL", "gpt-6-astra"),
            "--cd",
            str(Path(cwd or temp).resolve()),
            "--output-last-message",
            str(out),
        ]
        for image in images:
            p = Path(image).resolve(strict=True)
            args.extend(["--image", str(p)])
        # The final '-' is an independent argument. Neither the prompt nor an image
        # name is interpreted as a command; the model sees exactly the named attachments.
        args.append("-")
        process = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )
        try:
            process.communicate(prompt, timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
        if process.returncode:
            raise RuntimeError(f"Codex CLI exited with status {process.returncode}")
        if not out.is_file() or not (answer := out.read_text().strip()):
            raise RuntimeError("Codex CLI did not produce a final answer")
        return answer


def record_reference(provider, output, status):
    scene = os.environ.get("LR_CODEX_OFFICE_OUTPUT")
    if not scene:
        return
    root = Path(scene).resolve()
    relative = Path(output).resolve().relative_to(root)
    row = (
        json.dumps({"provider": provider, "output": str(relative), "status": status})
        + "\n"
    )
    # A single append keeps concurrent object workers' records intact.
    with (root / "reference-events.jsonl").open("ab", buffering=0) as stream:
        stream.write(row.encode())
