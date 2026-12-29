"""Install as agent/study.py in the isolated GAMES checkout. Uses the study CLI wrapper."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from uuid import UUID

from agent import find_rollout

LAUNCHER = "973255607a1d4f231afda42922ac3ba5be10070c7b4096f98fc84c35b9431ebe"
ACCOUNT = Path("/account")
# GAMES 384c299b also allows native events without a separate function call.
IMAGE_TYPES = {"image_generation", "imageGeneration", "image_generation_call"}
DISALLOWED = {
    "CODEX_API_KEY",
    "CODEX_ACCESS_TOKEN",
    "CHATGPT_BASE_URL",
    "ANTHROPIC_API_KEY",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "GEMINI_API_KEY",
    "ATLAS_KEY",
}


def require_subscription(cli, env):
    """The pinned launcher ignores user config, fixes the provider and denies access to /account."""
    if env.get("CODEX_HOME") != str(ACCOUNT):
        raise RuntimeError("Expected isolated account directory")
    if any(
        key.upper().startswith(("OPENAI_", "AZURE_OPENAI_")) or key.upper() in DISALLOWED
        for key in env
    ):
        raise RuntimeError("Unexpected API or proxy settings")
    wrapper = shutil.which(cli, path=env.get("PATH"))
    if not wrapper or hashlib.sha256(Path(wrapper).read_bytes()).hexdigest() != LAUNCHER:
        raise RuntimeError("Expected the registered subscription launcher")
    status = subprocess.run(
        [cli, "login", "status"], env=env, capture_output=True, text=True, timeout=30
    )
    if (
        status.returncode
        or "Logged in using ChatGPT" not in (status.stdout + status.stderr).splitlines()
    ):
        raise RuntimeError("Requires the study ChatGPT subscription")


def require_receipt(thread, totals):
    """Reconcile the completed CLI turn before accepting a review, asset or scene edit."""
    log = find_rollout(thread)
    if log is None or not totals or str(UUID(thread)) != thread:
        raise ValueError("Missing subscription receipt")
    rows = {}
    sessions = []
    with log.open() as stream:
        for line in stream:
            event = json.loads(line)
            row = event["payload"]
            if event["type"] == "session_meta":
                sessions.append(row["id"])
            if (
                event["type"] in ("turn_context", "token_usage_record")
                and row["model"] != "gpt-6.3-astra"
            ):
                raise ValueError("Unexpected model in subscription receipt")
            if event["type"] == "token_usage_record":
                if (
                    not row["response_id"]
                    or rows.setdefault(row["response_id"], row["usage"]) != row["usage"]
                ):
                    raise ValueError("Invalid or conflicting response ID")
    if sessions != [thread] or not rows:
        raise ValueError("Missing responses or mismatched session")
    for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
        if sum(row[key] for row in rows.values()) != totals.get(key):
            raise ValueError("Subscription receipt totals differ")


def generated_blobs(events):
    """Only a matching native tool result may identify an image, never assistant prose."""
    threads = [e["thread_id"] for e in events if e["type"] == "thread.started"]
    if len(threads) != 1 or str(UUID(threads[0])) != threads[0]:
        raise ValueError("Unidentified image session")
    calls = {}
    native = []
    for event in events:
        item = event.get("payload", event.get("item", event))
        if isinstance(item, dict) and item.get("type") in IMAGE_TYPES:
            native.append(item)
        if event["type"] != "response_item":
            continue
        if item["type"] not in ("function_call", "custom_tool_call"):
            continue
        request = " ".join(str(item.get(k, "")) for k in ("name", "input", "arguments"))
        if "imagegen" in request or "image_generation" in request:
            if not item.get("call_id"):
                raise ValueError("Missing native image call ID")
            calls[item["call_id"]] = item["type"]
    folder = ACCOUNT / "generated_images" / threads[0]
    if not folder.exists():
        if calls or native:
            raise ValueError("Image generation was requested but no image was saved")
        return [], []
    paths = [p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
    if len(paths) != 1 or folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError("Ambiguous image folder")
    image = paths[0]
    if image.is_symlink() or not image.is_file() or not 0 < image.stat().st_size <= 64 * 1024**2:
        raise ValueError("Invalid native image")
    # A native event may save the output directly without a separate tool call.
    for item in native:
        if item.get("status") not in {"completed", "complete", "succeeded", "success"} or item.get("failure"):
            continue
        saved = item.get("saved_path") or item.get("savedPath")
        if saved and saved != str(image):
            raise ValueError("Mismatched native image path")
        if saved:
            return [image.read_bytes()], [
                dict(type=item["type"], id=item.get("id"), thread=threads[0])
            ]
    for event in events:
        if event["type"] != "response_item":
            continue
        item = event["payload"]
        call = item.get("call_id")
        if not call:
            continue
        if call in calls and item["type"] == calls[call] + "_output":
            content = item["output"]
            if not isinstance(content, list):
                continue
            image_returned = any(part.get("type") == "input_image" for part in content)
            path_returned = any(
                part.get("type") == "input_text" and str(image) in part["text"] for part in content
            )
            if image_returned and path_returned:
                return [image.read_bytes()], [
                    dict(type=calls[call], call_id=call, thread=threads[0])
                ]
    raise ValueError("Image lacks a matching native output for this session")
