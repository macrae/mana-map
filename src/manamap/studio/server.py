"""`manamap studio serve <set>` — the private set's viewer, on 127.0.0.1 only.

GET  /                      the viewer (static/index.html)
GET  /print.html?num=N      one card at print size (what `studio render` screenshots)
GET  /api/set               set.json + verify.json + feedback + art index
GET  /art/<num>/<file>      an art candidate from private/<set>/art/
POST /api/feedback          {num, kind, text} -> appended to feedback.jsonl
POST /api/select-art        {num, file} -> art/selected.json
"""
from __future__ import annotations

import json
import mimetypes
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from manamap.studio import art as art_mod
from manamap.studio import sandbox

STATIC = Path(__file__).parent / "static"


def read_feedback(slug: str) -> list[dict]:
    p = sandbox.path(slug, "feedback.jsonl")
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def append_feedback(slug: str, item: dict) -> dict:
    text = str(item.get("text", "")).strip()
    if not text:
        raise ValueError("empty feedback")
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "num": item.get("num"),
           "kind": str(item.get("kind") or "note"), "text": text, "status": "open"}
    p = sandbox.path(slug, "feedback.jsonl")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def snapshot(slug: str) -> dict:
    data = sandbox.load_set(slug)
    vp = sandbox.path(slug, "verify.json")
    return {"set": data,
            "verify": json.loads(vp.read_text()) if vp.exists() else None,
            "feedback": read_feedback(slug),
            "art": art_mod.index(slug)}


def make_handler(slug: str):
    art_root = sandbox.path(slug, "art").resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):                       # quiet
            pass

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, payload):
            self._send(code, json.dumps(payload, ensure_ascii=False).encode())

        def do_GET(self):
            url = urlparse(self.path)
            p = unquote(url.path)
            if p == "/api/set":
                return self._json(200, snapshot(slug))
            if p.startswith("/art/"):
                target = (art_root / p[len("/art/"):]).resolve()
                if art_root not in target.parents or not target.is_file():
                    return self._send(404, b"not found", "text/plain")
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                return self._send(200, target.read_bytes(), ctype)
            name = "index.html" if p in ("/", "") else p.lstrip("/")
            target = (STATIC / name).resolve()
            if STATIC.resolve() not in target.parents or not target.is_file():
                return self._send(404, b"not found", "text/plain")
            ctype = mimetypes.guess_type(target.name)[0] or "text/plain"
            return self._send(200, target.read_bytes(), ctype)

        def do_POST(self):
            p = urlparse(self.path).path
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if p == "/api/feedback":
                    return self._json(200, append_feedback(slug, body))
                if p == "/api/select-art":
                    return self._json(200, art_mod.select(slug, body["num"], body["file"]))
            except (ValueError, KeyError) as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(404, {"error": "no such endpoint"})

    return Handler


def main(args) -> int:
    sandbox.load_set(args.slug)                          # fail fast with the ingest hint
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.slug))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"studio: {args.slug} at {url}  (Ctrl-C to stop; local only)")
    if not getattr(args, "no_open", False):
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
