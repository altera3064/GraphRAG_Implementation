from __future__ import annotations

import argparse
import json
import os
from urllib.parse import urlsplit, urlunsplit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


TARGET_BASE = os.environ.get("OPENROUTER_TARGET_BASE", "https://openrouter.ai/api/v1")


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _forward(self) -> None:
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            self.send_response(500)
            body = b'{"error":"OPENROUTER_API_KEY is not set"}'
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length) if content_length else None

        if body and self.path.endswith("/embeddings"):
            try:
                payload = json.loads(body.decode("utf-8"))
                if isinstance(payload, dict):
                    payload["encoding_format"] = "float"
                    body = json.dumps(payload).encode("utf-8")
            except Exception:
                pass

        parsed_target = urlsplit(TARGET_BASE)
        request_path = self.path
        if request_path.startswith("/v1/"):
            request_path = request_path[3:]
        elif request_path == "/v1":
            request_path = "/"
        target_url = urlunsplit(
            (
                parsed_target.scheme,
                parsed_target.netloc,
                f"{parsed_target.path.rstrip('/')}{request_path}",
                "",
                "",
            )
        )
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": self.headers.get("Content-Type", "application/json"),
        }
        if org := self.headers.get("OpenAI-Organization"):
            headers["OpenAI-Organization"] = org
        if proj := self.headers.get("OpenAI-Project"):
            headers["OpenAI-Project"] = proj
        if ref := self.headers.get("HTTP-Referer"):
            headers["HTTP-Referer"] = ref
        if title := self.headers.get("X-Title"):
            headers["X-Title"] = title

        request = Request(target_url, data=body, headers=headers, method=self.command)

        try:
            with urlopen(request, timeout=300) as response:
                payload = response.read()
                self.send_response(response.status)
                for key, value in response.headers.items():
                    if key.lower() in {"transfer-encoding", "connection", "content-encoding"}:
                        continue
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
        except HTTPError as exc:
            payload = exc.read()
            self.send_response(exc.code)
            for key, value in exc.headers.items():
                if key.lower() in {"transfer-encoding", "connection", "content-encoding"}:
                    continue
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except URLError as exc:
            message = json.dumps({"error": str(exc)}).encode("utf-8")
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(message)))
            self.end_headers()
            self.wfile.write(message)

    def do_GET(self) -> None:  # noqa: N802
        self._forward()

    def do_POST(self) -> None:  # noqa: N802
        self._forward()

    def do_PUT(self) -> None:  # noqa: N802
        self._forward()

    def do_PATCH(self) -> None:  # noqa: N802
        self._forward()

    def do_DELETE(self) -> None:  # noqa: N802
        self._forward()

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"{self.address_string()} - {fmt % args}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Local OpenAI-compatible proxy.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), ProxyHandler)
    print(f"Proxy listening on http://{args.host}:{args.port} -> {TARGET_BASE}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
