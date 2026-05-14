from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


DEFAULT_HOST = os.environ.get("HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("PORT", "11435"))
DEFAULT_MODEL = os.environ.get("CODEX_MODEL", "gpt-5.4-mini")
DEFAULT_REASONING = os.environ.get("CODEX_REASONING", "medium")
CODEX_BIN = os.environ.get("CODEX_BIN", "codex")

AVAILABLE_MODELS = ("gpt-5.4", "gpt-5.4-mini", "gpt-5.3-codex", "gpt-5.2")
AVAILABLE_REASONING = ("low", "medium", "high", "xhigh")


def _now_unix() -> int:
    return int(time.time())


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json_response(status: int, payload: dict[str, Any]) -> tuple[int, bytes]:
    return status, json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if kind == "text":
                parts.append(str(item.get("text", "")))
            elif kind == "image_url":
                url = item.get("image_url", {}).get("url")
                if url:
                    parts.append(f"[image_url:{url}]")
        return "\n".join(part for part in parts if part)
    return ""


def _is_data_url(url: str) -> bool:
    return url.startswith("data:")


def _decode_data_url(url: str) -> tuple[str, bytes]:
    header, _, data = url.partition(",")
    mime_type = "application/octet-stream"
    if ";" in header and ":" in header:
        mime_type = header[5:].split(";", 1)[0]
    payload = base64.b64decode(data)
    return mime_type, payload


def _build_codex_prompt(messages: list[dict[str, Any]]) -> str:
    segments: list[str] = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        text = _extract_text(content)
        if not text:
            continue
        segments.append(f"{role.upper()}:\n{text}")
    return "\n\n".join(segments)


def _run_codex(prompt: str, model: str, reasoning: str, images: list[tuple[str, bytes]], extra: dict[str, Any]) -> dict[str, Any]:
    cmd = [
        CODEX_BIN,
        "exec",
        "--model",
        model,
        "--reasoning",
        reasoning,
        "--json",
        "--quiet",
        prompt,
    ]
    env = os.environ.copy()
    if images:
        env["CODEX_PROXY_IMAGES"] = json.dumps(
            [{"mime_type": mime_type, "bytes_b64": base64.b64encode(payload).decode("ascii")} for mime_type, payload in images]
        )
    if extra:
        env["CODEX_PROXY_REQUEST"] = json.dumps(extra, ensure_ascii=False)

    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or f"codex exited {proc.returncode}")

    stdout = proc.stdout.strip()
    if not stdout:
        return {"text": ""}
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        return {"text": stdout}


class CodexProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0"))
        return self.rfile.read(length) if length else b""

    def _handle_health(self) -> None:
        self._send_json(
            200,
            {
                "ok": True,
                "model": DEFAULT_MODEL,
                "reasoning": DEFAULT_REASONING,
                "codex_bin": CODEX_BIN,
                "time": _now_iso(),
            },
        )

    def _handle_models(self) -> None:
        self._send_json(
            200,
            {
                "object": "list",
                "data": [
                    {
                        "id": model,
                        "object": "model",
                        "created": _now_unix(),
                        "owned_by": "codex",
                    }
                    for model in AVAILABLE_MODELS
                ],
            },
        )

    def _handle_chat_completions(self) -> None:
        raw_body = self._read_body()
        try:
            request = json.loads(raw_body.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send_json(400, {"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}})
            return

        if request.get("stream"):
            self._send_json(400, {"error": {"message": "stream is not supported", "type": "invalid_request_error"}})
            return

        messages = request.get("messages", [])
        if not isinstance(messages, list):
            self._send_json(400, {"error": {"message": "messages must be a list", "type": "invalid_request_error"}})
            return

        model = str(request.get("model") or DEFAULT_MODEL)
        reasoning = str(request.get("reasoning_effort") or request.get("reasoning") or DEFAULT_REASONING)
        if model not in AVAILABLE_MODELS:
            model = DEFAULT_MODEL
        if reasoning not in AVAILABLE_REASONING:
            reasoning = DEFAULT_REASONING

        prompt = _build_codex_prompt(messages)
        image_inputs: list[tuple[str, bytes]] = []
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict) or item.get("type") != "image_url":
                    continue
                image_url = item.get("image_url", {}).get("url")
                if isinstance(image_url, str) and _is_data_url(image_url):
                    image_inputs.append(_decode_data_url(image_url))

        try:
            codex_result = _run_codex(prompt, model=model, reasoning=reasoning, images=image_inputs, extra=request)
        except Exception as exc:
            self._send_json(
                500,
                {
                    "error": {
                        "message": str(exc),
                        "type": "server_error",
                    }
                },
            )
            return

        text = ""
        if isinstance(codex_result, dict):
            for key in ("output", "text", "response", "content"):
                value = codex_result.get(key)
                if isinstance(value, str) and value.strip():
                    text = value
                    break
            if not text and isinstance(codex_result.get("choices"), list):
                first = codex_result["choices"][0] if codex_result["choices"] else {}
                if isinstance(first, dict):
                    message = first.get("message", {})
                    if isinstance(message, dict):
                        text = str(message.get("content", ""))

        if not text:
            text = json.dumps(codex_result, ensure_ascii=False)

        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        self._send_json(
            200,
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": _now_unix(),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": text,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            },
        )

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._handle_health()
            return
        if self.path == "/v1/models":
            self._handle_models()
            return
        self._send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/v1/chat/completions":
            self._handle_chat_completions()
            return
        self._send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"{self.address_string()} - {fmt % args}")


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenAI-compatible Codex proxy server.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), CodexProxyHandler)
    print(f"Codex proxy listening on http://{args.host}:{args.port}")
    print(f"Default model={DEFAULT_MODEL} reasoning={DEFAULT_REASONING}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
