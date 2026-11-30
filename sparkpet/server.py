"""Minimal dependency-free web observation window (stdlib http only).

GET  /              -> dashboard/index.html
GET  /api/state     -> full JSON snapshot (also marks owner present)
POST /api/interact  -> {"action": feed|pet|talk|scold|throw_toy}
GET  /health        -> {"ok": true}
LAN only — never exposed to the public internet; no outbound calls.
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__

DASH_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard")
VALID_ACTIONS = {"feed", "pet", "talk", "scold", "throw_toy", "signalA", "signalB"}


def make_handler(state, world, minds, senses, proprio):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # silence per-request spam
            pass

        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                try:
                    with open(os.path.join(DASH_DIR, "index.html"), "rb") as f:
                        self._send(200, f.read(), "text/html; charset=utf-8")
                except FileNotFoundError:
                    self._send(500, {"error": "dashboard missing"})
            elif path in ("/api/state", "/api/observe"):
                st = state
                if path == "/api/state":
                    st.owner_last_seen = time.time()
                with st.lock:
                    snap = {
                        "version": __version__,
                        "ts": time.time(),
                        "server_time": time.strftime("%H:%M:%S"),
                        "uptime_s": round(time.time() - st.started_at),
                        "brain_state": st.brain_state,
                        "drives": {k: round(v, 3) for k, v in st.drives.items()},
                        "valence": round(st.valence, 2),
                        "pet": {k: (round(v, 3) if isinstance(v, float) else v)
                                for k, v in st.pet.items()},
                        "objects": world.objects() + list(st.surface.objects()),
                        "play_memory": st.play_memory.snapshot(),
                        "mind": minds.export(),
                        "thoughts": st.thoughts[-5:][::-1],
                        "stats": dict(st.stats),
                        "behavior": dict(st.behavior),
                        "experiences": list(st.experiences),
                        "proprio": st.proprio,
                        "senses": senses.status(),
                        "owner_present": st.owner_present(),
                        "night": time.localtime().tm_hour >= 23 or time.localtime().tm_hour < 7,
                    }
                self._send(200, snap)
            elif path == "/health":
                hb = state.stats.get("heartbeat_ts", 0.0)   # float: atomic
                ok = time.time() - hb < 15
                self._send(200 if ok else 503, {"ok": ok, "version": __version__,
                                 "ticks_ok": state.stats.get("ticks_ok", 0),
                                 "errors": state.stats.get("tick_errors", 0),
                                 "heartbeat_ts": hb,
                                 "bpm": round(state.proprio.get("heart_rate", 0.0), 1)})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path.split("?")[0] != "/api/interact":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                return self._send(400, {"error": "bad json"})
            action = body.get("action")
            if action not in VALID_ACTIONS:
                return self._send(400, {"error": f"unknown action {action!r}"})
            state.push_event({"action": action, "ts": time.time()})
            proprio.touch()
            self._send(200, {"ok": True, "queued": action})

    return Handler


def serve(state, world, minds, senses, proprio, host="0.0.0.0", port=8080):
    httpd = ThreadingHTTPServer((host, port), make_handler(state, world, minds, senses, proprio))
    threading.Thread(target=httpd.serve_forever, daemon=True, name="http").start()
    return httpd
