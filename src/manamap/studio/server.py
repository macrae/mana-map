"""`manamap studio serve <set>` — the private set's viewer, on 127.0.0.1 only.

GET  /                      the viewer (static/index.html)
GET  /print.html?num=N      one card at print size (what `studio render` screenshots)
GET  /api/set               set.json + verify.json + feedback + art index
GET  /art/<num>/<file>      an art candidate from private/<set>/art/
POST /api/feedback          {num, kind, text} -> appended to feedback.jsonl
POST /api/select-art        {num, file} -> art/selected.json
POST /api/edit              {num, fields, reason} -> cards.csv (studio.edit; private git commit)
POST /api/feedback-status   {ts, num, status} -> marks a note open/done
GET  /proto/<file>          a prototype image from private/<set>/prototypes/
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
from manamap.studio import edit as edit_mod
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


def set_feedback_status(slug: str, ts: str, num, status: str) -> dict:
    if status not in ("open", "done"):
        raise ValueError(f"status must be open or done, not {status!r}")
    rows, hit = read_feedback(slug), None
    for r in rows:
        if r["ts"] == ts and r.get("num") == num:
            r["status"], hit = status, r
    if hit is None:
        raise ValueError("no such feedback")
    sandbox.path(slug, "feedback.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return hit


def prototypes(slug: str) -> dict:
    """{num: [file, …]} from prototypes/NNN-*.png (000 = a style reference)."""
    d = sandbox.path(slug, "prototypes")
    out = {}
    if d.exists():
        for f in sorted(d.iterdir()):
            head = f.name.split("-", 1)[0]
            if head.isdigit() and f.suffix.lower() in art_mod.IMAGE_EXT:
                out.setdefault(str(int(head)), []).append(f.name)
    return out


def history(slug: str, limit: int = 30) -> list[dict]:
    import subprocess
    d = sandbox.set_dir(slug)
    if not (d / ".git").exists():
        return []
    out = subprocess.run(["git", "log", f"-{limit}", "--format=%h%x09%ad%x09%s",
                          "--date=format:%Y-%m-%d %H:%M"], cwd=d,
                         capture_output=True, text=True).stdout
    return [dict(zip(("sha", "date", "subject"), line.split("\t", 2)))
            for line in out.splitlines() if line]


def docs(slug: str) -> dict:
    """The set's hand-written pages: characters/*.md and proposals/*.md."""
    out = {"story": {}}
    lore = sandbox.path(slug, "lore.md")
    if lore.exists():
        out["story"]["lore"] = lore.read_text(encoding="utf-8")
    for folder in ("characters", "proposals"):
        d = sandbox.path(slug, folder)
        out[folder] = ({f.stem: f.read_text(encoding="utf-8") for f in sorted(d.glob("*.md"))}
                       if d.exists() else {})
    return out


def _neighbors(slug: str) -> dict:
    """{num: [nearest real cards]} from neighbors.json, {} until it is computed."""
    p = sandbox.path(slug, "neighbors.json")
    if not p.exists():
        return {}
    return {str(r["num"]): r["nearest"] for r in json.loads(p.read_text())["cards"]}


def flavor_proposal(slug: str) -> dict | None:
    """The newest proposals/*flavor*.json: rows of {num, current, proposed, keep}."""
    files = sorted(sandbox.path(slug, "proposals").glob("*flavor*.json")) \
        if sandbox.path(slug, "proposals").exists() else []
    return json.loads(files[-1].read_text()) if files else None


def snapshot(slug: str) -> dict:
    data = sandbox.load_set(slug)
    vp = sandbox.path(slug, "verify.json")
    return {"set": data,
            "verify": json.loads(vp.read_text()) if vp.exists() else None,
            "feedback": read_feedback(slug),
            "art": art_mod.index(slug),
            "prototypes": prototypes(slug),
            "history": history(slug),
            "docs": docs(slug),
            "neighbors": _neighbors(slug),
            "flavor": flavor_proposal(slug),
            "stages": stages(slug, data["cards"])}


def stages(slug: str, cards: list) -> dict:
    """Each card's place in the nine-stage pipeline, plus its framed and polished files."""
    from manamap.studio import pipeline, polish
    out = {}
    for c in cards:
        s = pipeline.stage_of(slug, c)
        rec = polish.latest(slug, c)
        doc = pipeline.load(slug, c)
        s["framed"] = f"{c['num']}/final/framed.png" if polish.framed_record(slug, c) else None
        s["polished"] = f"{c['num']}/final/{rec['file']}" if rec else None
        s["art_approved"] = doc.get("art_approved")
        s["final_approved"] = doc.get("final_approved")
        out[str(c["num"])] = s
    return out


def make_handler(slug: str):
    art_root = sandbox.path(slug, "art").resolve()
    proto_root = sandbox.path(slug, "prototypes").resolve()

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
            if p.startswith("/art/") or p.startswith("/proto/"):
                root = art_root if p.startswith("/art/") else proto_root
                target = (root / p.split("/", 2)[2]).resolve()
                if root not in target.parents or not target.is_file():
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
                if p == "/api/edit":
                    fields = body.get("fields") or {}
                    reason = str(body.get("reason") or "").strip()
                    label = ", ".join(sorted(fields))
                    msg = f"viewer edit #{body['num']}: {label}" + (f" -- {reason}" if reason else "")
                    return self._json(200, edit_mod.update(slug, {body["num"]: fields}, msg))
                if p == "/api/edit-many":
                    changes = {int(k): v for k, v in (body.get("changes") or {}).items()}
                    reason = str(body.get("reason") or "viewer edit").strip()
                    return self._json(200, edit_mod.update(slug, changes, reason))
                if p == "/api/feedback-status":
                    return self._json(200, set_feedback_status(
                        slug, body["ts"], body.get("num"), body["status"]))
                if p == "/api/approve":
                    from manamap.studio import pipeline
                    card = next(c for c in sandbox.load_set(slug)["cards"]
                                if str(c["num"]) == str(body["num"]))
                    if body.get("on", True) is False:
                        pipeline.unapprove(slug, card, body["which"], body.get("words", ""))
                    else:
                        # The viewer's toggle: an empty note is still Sean's click.
                        words = (body.get("words") or "").strip() or "approved in the viewer"
                        pipeline.approve(slug, card, body["which"], words)
                    return self._json(200, pipeline.stage_of(slug, card))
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
