"""Offline CLI and localhost-only screenshot assistant. No instrument APIs."""
from __future__ import annotations
from pathlib import Path
import base64
import json
import subprocess
from .screen_policy import advise_screens, policy
from .screen_read import inspect_screen


def add_screen_parser(actions):
    p = actions.add_parser(
        "screen",
        help="Review a screenshot or start the local angle-by-angle assistant.",
    )
    p.add_argument("input", type=Path, nargs="?")
    p.add_argument("--theta", type=float)
    p.add_argument(
        "--state",
        type=Path,
        help="Existing session.json with earlier confirmed readings",
    )
    p.add_argument(
        "--ocr",
        type=Path,
        help="Use previously exported Vision lines instead of running Vision",
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--serve", action="store_true")
    p.add_argument("--open-browser", action="store_true")


def _check(doc, record=None):
    cfg = policy(**doc.get("config", {"reorder": False}))
    history = doc.get("events", [])
    if not isinstance(history, list) or len(history) > 1200:
        raise ValueError("一次只接受一条扫描线的记录。")
    if record is not None:
        history = [*history, record]
    out = advise_screens(history, cfg)
    valid = out["accepted"] == len(history)
    session = dict(schema=10, config=cfg, events=history[: out["accepted"]])
    return dict(session=session, record=record, decision=out, valid=valid)


def run_screen(args):
    if args.serve:
        if args.input or args.out or args.theta is not None or args.ocr or args.state:
            raise ValueError("Use --serve alone, optionally with --open-browser.")
        return serve(args.open_browser)
    if args.input is None or args.theta is None or not args.out:
        raise ValueError("Use IMAGE --theta TH --out NEW_DIRECTORY or --serve.")
    doc = json.loads(args.state.read_text()) if args.state else {}
    tokens = json.loads(args.ocr.read_text()) if args.ocr else None
    if isinstance(tokens, dict):
        import hashlib

        if (
            "sha" in tokens
            and tokens["sha"] != hashlib.sha256(args.input.read_bytes()).hexdigest()
        ):
            raise ValueError("OCR source mismatch.")
        tokens = tokens["tokens"]
    record = inspect_screen(args.input.read_bytes(), args.theta, tokens=tokens)
    result = _check(doc, record)
    args.out.mkdir(parents=True, exist_ok=False)
    for name in ("session", "decision", "record"):
        (args.out / (name + ".json")).write_text(
            json.dumps(result[name], indent=2, allow_nan=False)
        )
    if record["trace"]:
        import csv

        g = record["trace"]
        with (args.out / "display.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["axis_" + g["unit"], "intensity_display_only"])
            w.writerows(zip(g["x"], g["y"]))
    print(json.dumps(result["decision"], ensure_ascii=False))
    return 0


def serve(open_browser=False, port=0):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import webbrowser

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, content, status=200, typ="application/json"):
            data = (
                content
                if isinstance(content, bytes)
                else json.dumps(content, allow_nan=False).encode()
            )
            self.send_response(status)
            self.send_header("Content-Type", typ + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/" or self.headers.get("Host") != host:
                return self.send({}, 404)
            self.send(
                Path(__file__).with_name("screen.html").read_bytes(), typ="text/html"
            )

        def do_POST(self):
            if (
                self.path != "/read"
                or self.headers.get("Host") != host
                or self.headers.get("Origin") != url
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send({}, 403)
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 1 <= n <= 24_000_000:
                    raise ValueError("请缩小图片或分开记录。")
                doc = json.loads(self.rfile.read(n))
                rec = None
                if "image" in doc:
                    image = base64.b64decode(doc["image"], validate=True)
                    rec = inspect_screen(image, doc["theta"])
                result = _check(doc, rec)
                self.send(result)
            except (
                ValueError,
                TypeError,
                RuntimeError,
                KeyError,
                AttributeError,
                OverflowError,
                OSError,
                IndexError,
                ZeroDivisionError,
                subprocess.SubprocessError,
            ) as err:
                self.send(dict(error=str(err)[:200] or "请核对输入"), 400)

    with HTTPServer(("127.0.0.1", port), Handler) as s:
        host = f"127.0.0.1:{s.server_port}"
        url = "http://" + host
        print("MatterCU 本机回传页  " + url + "   Ctrl+C 退出", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            s.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    import sys

    serve("--open-browser" in sys.argv)
