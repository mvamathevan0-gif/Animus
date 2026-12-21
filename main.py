#!/usr/bin/env python3
"""PROJECT ANIMUS v3.3 - voice brain + WebSocket bridge + local HUD server.

Setup:   copy .env.example to .env and paste your keys (never commit .env)
Run:     python3 animus.py             HUD at http://localhost:8000, voice on if the audio packages are installed
         python3 animus.py --check     test both API keys, list usable models, then exit
         python3 animus.py --no-voice  HUD bridge and AI only (no microphone, wake word or Whisper)
Say:     "Hey Jarvis" ... "open vision" | "remember that ..." | "test the AI keys" | or type + ENTER.
Keyboard unlock while the HUD is locked: type  unlock
Health:  http://localhost:8000/health shows which keys and models are working (no secrets).
"""
import os
import re
import math
import array
import hmac
import socket
import secrets
import sys
import json
import time
import queue
import select
import signal
import shutil
import ctypes
import asyncio
import logging
import functools
import importlib
import threading
import subprocess
import http.server
from collections import deque
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# =====================================================================
# 1. LOGGING + OPTIONAL IMPORTS (a missing package never crashes the app)
# =====================================================================
log = logging.getLogger("animus")
log.setLevel(logging.INFO)
try:
    _fh = RotatingFileHandler(BASE_DIR / "animus.log", maxBytes=400_000, backupCount=2, encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(_fh)
except OSError:
    pass

IMPORT_ERRORS = {}

def _try_import(name):
    try:
        return importlib.import_module(name)
    except Exception as e:                # ImportError, or a broken install
        IMPORT_ERRORS[name] = f"{type(e).__name__}: {e}"
        return None

requests = _try_import("requests")
websockets = _try_import("websockets")
groq_mod = _try_import("groq")
genai_mod = _try_import("google.genai")

# =====================================================================
# 2. CONFIG (.env keys, ports, models)
# =====================================================================
PLACEHOLDER_RE = re.compile(r"^(your[_ -]|paste|xxx|changeme|<)", re.I)

def load_env(path):
    """Tiny .env loader: BOM-safe, understands `export KEY=...`, quotes and trailing comments. Real environment variables win."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        k, v = line.split("=", 1)
        v = v.strip()
        if v[:1] in "\"'" and v[-1:] == v[:1] and len(v) >= 2:
            v = v[1:-1]
        else:
            v = v.split(" #", 1)[0].strip()
        os.environ.setdefault(k.strip(), v)
    return True

ENV_FOUND = load_env(BASE_DIR / ".env")

HTTP_PORT, WS_PORT = 8000, 8765
HUD_URL = f"http://localhost:{HTTP_PORT}/index.html"
ALLOWED_ORIGINS = [f"http://localhost:{HTTP_PORT}", f"http://127.0.0.1:{HTTP_PORT}"]
if os.environ.get("ANIMUS_ALLOW_FILE") == "1":      # lets you test with the HUD opened straight from a file
    ALLOWED_ORIGINS.append("null")

RATE, CHUNK = 16000, 1280
WAKE_THRESHOLD = 0.45
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma2:2b")

def _models(var, default):
    return [m.strip() for m in os.environ.get(var, default).split(",") if m.strip()]

GROQ_MODELS = _models("GROQ_MODELS", "llama-3.3-70b-versatile,llama-3.1-8b-instant")
GEMINI_MODELS = _models("GEMINI_MODELS", "gemini-2.5-flash,gemini-2.5-flash-lite")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GEMINI_API_KEY = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")).strip()

RUNNING = True
LOCKED = False                          # mirrors the HUD lock (palm held 3s)
ESTOP = False                           # mirrors the HUD emergency stop
MOOD = "normal"                          # set by the HUD (precision, experiment, caution, brief, sleepy, curious, bored); it flavours AI answers
MOOD_STYLE = {
    "precision": " Current mode: precision. Answer in one or two short, exact sentences with numbers and units where they help. No filler, no jokes.",
    "experiment": " Current mode: quick. Be fast and snappy: one or two short, lively sentences. Never suggest moves that could overshoot or damage the hardware.",
    "caution": " Current mode: visitor. The person is new to this. Be friendly, explain simply, state warnings and limits plainly, and never encourage risky moves.",
    "brief": " Current mode: booth. Answer in the fewest words possible, ideally one short sentence, because people are reading this at a busy stand.",
    "sleepy": " Current mood: sleepy. Sound drowsy, with short sentences, but still be helpful.",
    "curious": " Current mood: curious. Sound intrigued, and ask a short follow-up question when it fits, but answer first.",
    "bored": " Current mood: bored. Sound a bit flat and unimpressed, brief, never rude, and still correct and helpful.",
}
WAKE_EVENT = threading.Event()          # set by the HUD (peace-sign gesture)
COMMANDS = queue.Queue()                # text commands typed in the HUD
BROWSER_VOICE_AT = 0.0                  # when the HUD last forwarded a command heard by browser speech recognition
LAST_GOOD = {}                          # remembers which model last worked
HISTORY = deque(maxlen=16)              # rolling chat memory (persisted)
latest_servo_angles = {k: 180 for k in ("thumb", "index", "middle", "ring", "pinky")}

# =====================================================================
# 3. AI PROVIDERS: status tracking, clear error messages, retries
# =====================================================================
AI = {
    "groq": {"label": "Groq", "pip": "groq", "key": False, "package": groq_mod is not None, "ok": None, "error": "", "models": []},
    "gemini": {"label": "Gemini", "pip": "google-genai", "key": False, "package": genai_mod is not None, "ok": None, "error": "", "models": []},
}

def _usable_key(provider, key):
    st = AI[provider]
    if not key:
        st["error"] = "no key set, add it to .env" if ENV_FOUND else "no key set (copy .env.example to .env and paste it in)"
        return False
    if PLACEHOLDER_RE.match(key) or key.endswith("_here"):
        st["error"] = "the key in .env is still the placeholder"
        return False
    st["key"] = True
    return True

def _setup(provider, mod, key, factory):
    """Build a provider client, recording exactly why it is unavailable when it cannot be."""
    st = AI[provider]
    has_key = _usable_key(provider, key)
    if not mod:
        st["error"] = f"package not installed (pip install {st['pip']})"
        return None
    if not has_key:
        return None
    try:
        return factory()
    except Exception as e:
        st["error"] = f"could not start the client: {e}"
        return None

groq_client = _setup("groq", groq_mod, GROQ_API_KEY, lambda: groq_mod.Groq(api_key=GROQ_API_KEY, timeout=15))
gemini_client = _setup("gemini", genai_mod, GEMINI_API_KEY,
                       lambda: genai_mod.Client(api_key=GEMINI_API_KEY, http_options=genai_mod.types.HttpOptions(timeout=20000)))

def public_ai():
    """Status for the HUD and /health. Never includes the keys themselves."""
    return {k: {f: v[f] for f in ("label", "key", "package", "ok", "error", "models")} for k, v in AI.items()}

def ai_summary():
    parts = []
    for st in AI.values():
        if st["ok"]:
            parts.append(f"{st['label']} works")
        else:
            parts.append(f"{st['label']}: {st['error'] or 'not tested yet'}")
    return "; ".join(parts)

def explain_error(exc):
    """Turn an SDK exception into (kind, plain-English reason)."""
    text = f"{type(exc).__name__} {exc}".lower()
    code = (getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
            or getattr(exc, "code", None))
    if code in (401, 403) or any(w in text for w in ("api key not valid", "invalid api key", "invalid_api_key", "api_key_invalid", "unauthorized", "permission denied", "authentication")):
        return "auth", "the key was rejected, check it in .env"
    if code == 404 or any(w in text for w in ("not found", "does not exist", "model_not_found", "decommissioned")):
        return "model", "that model is not available to this key"
    if code == 429 or any(w in text for w in ("rate limit", "rate_limit", "quota", "resource_exhausted", "too many requests")):
        return "rate", "rate limit or quota reached, try again shortly"
    if "timeout" in text or "timed out" in text:
        return "timeout", "the request timed out"
    if any(w in text for w in ("connection", "network", "name resolution", "getaddrinfo", "unreachable", "ssl", "dns")):
        return "network", "no internet connection"
    return "other", str(exc)[:140] or type(exc).__name__

def _order(models, key):
    good = LAST_GOOD.get(key)
    return [good] + [m for m in models if m != good] if good in models else list(models)

def pipe(stage, **kw):
    """Tell the HUD where a command is in its journey (wake, heard, which provider, answered, speaking). Cheap when no HUD is open."""
    if CLIENTS:
        push("pipe", stage=stage, **kw)

def _try_models(provider, models, call):
    """Try each model in turn. A bad key stops immediately; busy or flaky errors get one quick retry."""
    st = AI[provider]
    last = ""
    for m in _order(models, provider):
        for attempt in (1, 2):
            try:
                print(f"[ANIMUS Core] {st['label']} ({m})...", flush=True)
                pipe("route", provider=provider, model=m, attempt=attempt)
                t0 = time.time()
                out = call(m)
                if out:
                    pipe("reply", provider=provider, model=m, ms=int((time.time() - t0) * 1000))
                    LAST_GOOD[provider] = m
                    st.update(ok=True, error="")
                    return out
                last = "the model returned an empty answer"
                break
            except Exception as e:
                kind, why = explain_error(e)
                last = why
                log.warning("%s %s attempt %d failed: %s: %s", provider, m, attempt, type(e).__name__, e)
                print(f"[{st['label']} error ({m})]: {why}", flush=True)
                pipe("route_error", provider=provider, why=why[:80])
                if kind == "auth":
                    st.update(ok=False, error=why)
                    return None
                if kind in ("rate", "timeout", "network") and attempt == 1:
                    time.sleep(0.7)
                    continue
                break
    st.update(ok=False, error=last or "no answer")
    return None

def clean_messages(messages):
    """Providers want a non-empty conversation that starts with the user and alternates roles."""
    out = []
    for m in messages:
        text = (m.get("content") or "").strip()
        if not text:
            continue
        if out and out[-1]["role"] == m["role"]:
            out[-1] = {"role": m["role"], "content": text}
        else:
            out.append({"role": m["role"], "content": text})
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out

def ask_groq(messages):
    if not groq_client:
        return None
    msgs = [{"role": "system", "content": system_prompt()}] + clean_messages(messages)
    def call(m):
        r = groq_client.chat.completions.create(model=m, messages=msgs, temperature=0.4, max_tokens=400)
        return (r.choices[0].message.content or "").strip()
    return _try_models("groq", GROQ_MODELS, call)

def ask_gemini(messages):
    if not gemini_client:
        return None
    t = genai_mod.types
    contents = [t.Content(role="user" if m["role"] == "user" else "model", parts=[t.Part(text=m["content"])])
                for m in clean_messages(messages)]
    def call(m):
        r = gemini_client.models.generate_content(
            model=m, contents=contents,
            config=t.GenerateContentConfig(system_instruction=system_prompt(), temperature=0.4, max_output_tokens=400))
        return (getattr(r, "text", "") or "").strip()
    return _try_models("gemini", GEMINI_MODELS, call)

def discover_models():
    """Ask each provider which models your key can use, so a retired model name never blocks you."""
    global GROQ_MODELS, GEMINI_MODELS
    print(f"[ANIMUS Core] .env: {'found' if ENV_FOUND else 'NOT FOUND (copy .env.example to .env)'} | "
          f"Groq key: {'ok' if AI['groq']['key'] else 'missing'} | Gemini key: {'ok' if AI['gemini']['key'] else 'missing'}")
    if groq_client:
        try:
            ids = [m.id for m in groq_client.models.list().data]
            keep = [m for m in GROQ_MODELS if m in ids]
            if not keep:
                keep = [i for i in ids if i.startswith(("llama", "openai/", "qwen", "moonshotai/"))
                        and not any(x in i for x in ("guard", "whisper", "tts", "prompt-guard"))][:3]
            if keep:
                GROQ_MODELS = keep
            AI["groq"]["models"] = list(GROQ_MODELS)
            print(f"[ANIMUS Core] Groq models in use: {GROQ_MODELS}")
        except Exception as e:
            kind, why = explain_error(e)
            if kind == "auth":
                AI["groq"].update(ok=False, error=why)
            print(f"[Groq] could not list models: {why}")
    if gemini_client:
        try:
            names = []
            for m in gemini_client.models.list():
                actions = getattr(m, "supported_actions", None) or []
                if actions and "generateContent" not in actions:
                    continue
                names.append(m.name.removeprefix("models/"))
            keep = [m for m in GEMINI_MODELS if m in names]
            if not keep:
                bad = ("image", "tts", "live", "embed", "thinking", "exp", "audio", "robotics", "computer")
                keep = [n for n in names if n.startswith("gemini") and "flash" in n and not any(x in n for x in bad)][:3]
            if keep:
                GEMINI_MODELS = keep
            AI["gemini"]["models"] = list(GEMINI_MODELS)
            print(f"[ANIMUS Core] Gemini models in use: {GEMINI_MODELS}")
        except Exception as e:
            kind, why = explain_error(e)
            if kind == "auth":
                AI["gemini"].update(ok=False, error=why)
            print(f"[Gemini] could not list models: {why}")

def run_ai_check():
    """Make one tiny request to each provider. Returns a printable list and updates the HUD."""
    lines = []
    for key, ask in (("groq", ask_groq), ("gemini", ask_gemini)):
        st = AI[key]
        if st["error"] and not (st["key"] and st["package"]):
            lines.append(f"{st['label']}: {st['error']}")
            continue
        reply = ask([{"role": "user", "content": "Reply with the single word OK."}])
        lines.append(f"{st['label']}: WORKS ({reply[:40]})" if reply else f"{st['label']}: FAILED, {st['error']}")
    push("ai_status", ai=public_ai())
    return lines

def ai_unavailable_message():
    detail = []
    for st in AI.values():
        if not st["ok"]:
            detail.append(f"{st['label']}: {st['error'] or 'not tested yet'}")
    return ("I could not reach the AI. " + "; ".join(detail) + ". Run python3 animus.py --check to test your keys.") if detail else \
           "I could not reach the AI right now."

# =====================================================================
# 4. PERSISTENT MEMORY (animus_memory.json, gitignored by default)
# =====================================================================
MEMORY_FILE = BASE_DIR / "animus_memory.json"
MEMORY = {"facts": [], "history": []}

def load_memory():
    try:
        data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
        MEMORY["facts"] = [str(f)[:200] for f in data.get("facts", [])][-50:]
        for m in data.get("history", [])[-16:]:
            if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
                HISTORY.append({"role": m["role"], "content": m["content"]})
        print(f"[ANIMUS Memory] Loaded {len(MEMORY['facts'])} facts, {len(HISTORY)} messages.")
    except (OSError, ValueError, AttributeError):
        print("[ANIMUS Memory] Starting fresh.")

def save_memory():
    MEMORY["history"] = list(HISTORY)
    tmp = MEMORY_FILE.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(MEMORY, indent=2), encoding="utf-8")
        os.replace(tmp, MEMORY_FILE)
    except OSError as e:
        print(f"[ANIMUS Memory] Save failed: {e}")

# =====================================================================
# 5. HUD BRIDGE: static server (index.html and /health) + WebSocket
# =====================================================================
MP_DIR = BASE_DIR / "mediapipe"
MP_NAME_RE = re.compile(r"[A-Za-z0-9_.\-]+")

def mediapipe_file(path):
    """/mediapipe/<name> -> the file in the mediapipe folder next to this script (the hand-tracking model and code, so tracking works offline), or None.
    Only a plain file name in that one folder: no sub-folders, no '..', nothing else from this directory."""
    if not path.startswith("/mediapipe/"):
        return None
    name = path[len("/mediapipe/"):]
    if not MP_NAME_RE.fullmatch(name) or name.startswith("."):
        return None
    f = MP_DIR / name
    return f if f.is_file() else None

class HudHandler(http.server.SimpleHTTPRequestHandler):
    """Serves index.html, the mediapipe/ files, and a read-only /health report. Nothing else from this folder."""
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".data": "application/octet-stream",
                      ".binarypb": "application/octet-stream", ".tflite": "application/octet-stream", ".js": "text/javascript"}
    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self.path = "/index.html"
            return super().do_GET()
        if mediapipe_file(path):
            self.path = path
            return super().do_GET()
        if path == "/health":
            body = json.dumps({"ok": True, "version": "3.3", "hud_clients": len(CLIENTS), "locked": LOCKED,
                               "estop": ESTOP, "remote": REMOTE["on"], "env_found": ENV_FOUND, "ai": public_ai()}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)
    def do_HEAD(self):                  # same rule as GET: without this, HEAD would reveal the size of any file in this folder (.env, the memory file)
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self.path = "/index.html"
            return super().do_HEAD()
        if mediapipe_file(path):
            self.path = path
            return super().do_HEAD()
        self.send_error(404)
    def end_headers(self):
        if self.path.split("?")[0].startswith("/mediapipe/"):
            self.send_header("Cache-Control", "public, max-age=604800")      # about 24 MB that never changes: the browser keeps it
        else:
            self.send_header("Cache-Control", "no-store")                    # always serve the latest index.html
        super().end_headers()
    def log_message(self, *a): pass

def start_http():
    handler = functools.partial(HudHandler, directory=str(BASE_DIR))
    try:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", HTTP_PORT), handler)
    except OSError as e:
        print(f"[ANIMUS Core] Could not start the HUD server on port {HTTP_PORT}: {e}.\n"
              f"              Another copy of animus.py may already be running. Close it and try again.")
        sys.exit(1)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

CLIENTS = set()
ws_loop = None

def push(type_, **data):
    """Thread-safe broadcast to every connected HUD."""
    if ws_loop is None or not CLIENTS:
        return
    payload = json.dumps({"type": type_, **data})
    async def _send():
        await asyncio.gather(*[c.send(payload) for c in list(CLIENTS)], return_exceptions=True)
    asyncio.run_coroutine_threadsafe(_send(), ws_loop)

def launch(*cmds):
    for cmd in cmds:
        try:
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except OSError:
            continue
    return False

GESTURE_ACTIONS = {
    "OPEN_TERMINAL": lambda: launch(["x-terminal-emulator"], ["garcon-url-handler", "terminal"]),
    "CLOSE_WINDOW": lambda: launch(["xdotool", "getactivewindow", "windowclose"],
                                   ["xdotool", "key", "ctrl+shift+w"]),
    "OPEN_911_PAGE": lambda: launch(["garcon-url-handler", "https://www.911memorial.org"]),
}

def clamp_angles(d):
    try:
        return {k: max(0, min(180, int(d[k]))) for k in latest_servo_angles}
    except (KeyError, TypeError, ValueError, OverflowError):
        return None

def set_locked(on):
    global LOCKED
    LOCKED = bool(on)
    print(f"\n[ANIMUS]: {'LOCKED' if LOCKED else 'UNLOCKED'}", flush=True)
    push("lock", on=LOCKED)

def handle_ws_message(msg):
    global latest_servo_angles, LOCKED, ESTOP, BROWSER_VOICE_AT, MOOD
    kind = msg.get("type")
    if kind == "text_command" and msg.get("source") == "voice":
        BROWSER_VOICE_AT = time.time()
    if kind == "robot_hand_angles":
        angles = clamp_angles(msg.get("data") or {})
        if angles:
            latest_servo_angles = angles
    elif kind == "gesture_command" and not LOCKED:
        action = GESTURE_ACTIONS.get(msg.get("action"))
        if action:
            print(f"\n⚡ [GESTURE]: {msg.get('action')}", flush=True)
            threading.Thread(target=action, daemon=True).start()
    elif kind == "wake" and not LOCKED:
        WAKE_EVENT.set()
    elif kind == "text_command" and not LOCKED:
        text = str(msg.get("text", ""))[:300].strip()
        if text:
            COMMANDS.put(text)
    elif kind == "ai_check":
        threading.Thread(target=run_ai_check, daemon=True).start()
    elif kind == "mood":
        mood = str(msg.get("mood", "normal"))
        MOOD = mood if mood in ("normal", "precision", "experiment", "caution", "brief", "sleepy", "curious", "bored") else "normal"
    elif kind == "lock":
        LOCKED = msg.get("on") is True
        print(f"\n[ANIMUS]: HUD {'LOCKED' if LOCKED else 'UNLOCKED'}", flush=True)
    elif kind == "estop":
        ESTOP = msg.get("on") is True
        print(f"\n[ANIMUS]: E-STOP {'ACTIVE' if ESTOP else 'cleared'}", flush=True)
    elif kind == "status":
        remote_status(msg)
    elif kind == "frame":
        remote_frame_in(msg)
    elif kind == "note_ack":
        remote_note_ack(msg)
    elif kind == "remote_enable":                      # the Phone remote switch in the HUD. It starts servers, so it must not run on the event loop's thread.
        threading.Thread(target=_remote_toggle, args=(msg.get("on") is True,), daemon=True).start()

async def ws_handler(ws):
    CLIENTS.add(ws)
    print("\n[ANIMUS WS]: HUD connected.", flush=True)
    try:
        await ws.send(json.dumps({"type": "hello", "wake_word": "hey jarvis", "ai": public_ai(), "estop": ESTOP, "locked": LOCKED}))
        await ws.send(json.dumps({"type": "remote_state", **remote_state()}))
        async for raw in ws:
            try:
                msg = json.loads(raw)
            except (ValueError, TypeError, RecursionError):
                continue
            if isinstance(msg, dict):
                try:
                    handle_ws_message(msg)
                except Exception:                      # one bad message must not drop the HUD's connection
                    log.exception("bad message from the HUD")
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        CLIENTS.discard(ws)
        print("\n[ANIMUS WS]: HUD disconnected.", flush=True)

def start_ws():
    global ws_loop
    ws_loop = asyncio.new_event_loop()
    def run():
        asyncio.set_event_loop(ws_loop)
        async def serve():
            async with websockets.serve(ws_handler, "127.0.0.1", WS_PORT, origins=ALLOWED_ORIGINS, max_size=2**17):
                await asyncio.Future()
        try:
            ws_loop.run_until_complete(serve())
        except OSError as e:
            print(f"[ANIMUS Core] Could not start the WebSocket on port {WS_PORT}: {e}")
    threading.Thread(target=run, daemon=True).start()

# =====================================================================
# 5b. PHONE REMOTE  (off until you turn it on: the "Phone remote" switch in the HUD, or start with --remote)
# What it is for: step away from the laptop and still see the camera feed and the status, hit STOP or LOCK, and type a note that pops up on the laptop.
# Every number the phone shows comes with its age ("2 s ago"), so you know whether to trust it.
# It is a relay, not a back door:
#   - it listens on the network only while it is on, and it makes a new secret link every time you turn it on
#   - the phone has to send that secret within 5 seconds of connecting; 5 wrong tries lock that address out for a minute
#   - the phone can only send: ping, estop, lock, a typed note (shown on the laptop, never run as a command) and a feed on/off switch.
#     It can stop the arm and lock it. It can NOT resume, unlock, run commands, launch programs or change keys.
# The link is plain http on your own network, so use your home Wi-Fi or your phone's hotspot, not a public network.
# =====================================================================
REMOTE_HTTP_PORT, REMOTE_WS_PORT = 8001, 8766
REMOTE_AUTH_SECONDS = 5.0                  # the phone must prove it knows the secret this fast
REMOTE_MAX_CLIENTS = 3
REMOTE_MAX_FAILS, REMOTE_LOCKOUT_SECONDS = 5, 60.0
REMOTE_RATE, REMOTE_BURST = 20.0, 30.0     # messages per second, and how many may arrive at once
REMOTE_NOTE_MAX = 280
JPEG_PREFIX = "data:image/jpeg;base64,"
B64_RE = re.compile(r"[A-Za-z0-9+/=]+")

REMOTE = {"on": False, "token": "", "url": "", "qr": "", "http": None, "ws": None, "fails": {}, "gen": 0}
REMOTE_CLIENTS = set()                     # authenticated phones (only touched from the event loop thread)
REMOTE_FEED = {}                           # phone -> does it want the camera feed
REMOTE_BUSY = set()                        # phones that are still receiving the previous frame: they skip the next one, so a slow phone never builds a queue
REMOTE_LAST = {"status": 0.0, "frame": 0.0}  # when the HUD last sent a status / a frame (monotonic seconds, 0 = never)

def lan_ips():
    """This computer's private IPv4 addresses, best guess first. No packet is sent."""
    ips = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ips.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.append(info[4][0])
    except OSError:
        pass
    seen, out = set(), []
    for ip in ips:
        if ip not in seen and not ip.startswith("127.") and not ip.startswith("169.254."):
            seen.add(ip)
            out.append(ip)
    return out

def remote_qr(url):
    """A QR code as an SVG data address, if the optional 'segno' package is installed. Otherwise empty: the HUD shows the link as text."""
    try:
        import segno
        return segno.make(url, error="m").svg_data_uri(scale=5, border=2, dark="#06121f", light="#ffffff")
    except Exception:
        return ""

def _locked_out(ip):
    n, until = REMOTE["fails"].get(ip, (0, 0.0))
    return n >= REMOTE_MAX_FAILS and time.monotonic() < until

def _fail(ip):
    n, until = REMOTE["fails"].get(ip, (0, 0.0))
    if time.monotonic() >= until:
        n = 0                                   # the last bad try (or lockout) is over a minute old: start counting again
    n += 1
    REMOTE["fails"][ip] = (n, time.monotonic() + REMOTE_LOCKOUT_SECONDS)
    if len(REMOTE["fails"]) > 200:              # never grow without bound
        REMOTE["fails"].clear()
    log.warning("remote: bad token from %s (%d)", ip, n)

class RemoteHandler(http.server.BaseHTTPRequestHandler):
    """Serves exactly one page, remote.html, and only at /r/<the secret>. Everything else is a 404."""
    server_version = "Animus"
    sys_version = ""
    def _page(self, head_only=False):
        ip = self.client_address[0]
        parts = self.path.split("?")[0].split("/")
        if len(parts) != 3 or parts[0] != "" or parts[1] != "r" or not REMOTE["on"]:
            return self.send_error(404)
        if _locked_out(ip):
            return self.send_error(429)
        if not hmac.compare_digest(parts[2].encode("utf-8", "ignore"), REMOTE["token"].encode()):
            _fail(ip)
            return self.send_error(404)
        try:
            body = (BASE_DIR / "remote.html").read_bytes().replace(b"__WS_PORT__", str(REMOTE_WS_PORT).encode())
        except OSError:
            return self.send_error(503, "remote.html is missing: put it next to animus.py")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src ws: wss:; img-src data:")
        self.end_headers()
        if not head_only:
            self.wfile.write(body)
    def do_GET(self): self._page()
    def do_HEAD(self): self._page(head_only=True)
    def log_message(self, *a): pass

def _remote_broadcast(payload):
    """Send to every phone. Safe to call from any thread."""
    if ws_loop is None or not REMOTE_CLIENTS:
        return
    data = json.dumps(payload)
    async def _send():
        await asyncio.gather(*[c.send(data) for c in list(REMOTE_CLIENTS)], return_exceptions=True)
    asyncio.run_coroutine_threadsafe(_send(), ws_loop)

def _remote_frame(img, w, h):
    """Camera frame from the HUD to the phones that want it. A phone still busy with the last frame skips this one."""
    if ws_loop is None or not REMOTE_CLIENTS:
        return
    data = json.dumps({"type": "frame", "img": img, "w": w, "h": h})
    async def _one(c):
        if c in REMOTE_BUSY or not REMOTE_FEED.get(c, True):
            return
        REMOTE_BUSY.add(c)
        try:
            await c.send(data)
        except Exception:
            pass
        finally:
            REMOTE_BUSY.discard(c)
    async def _all():
        await asyncio.gather(*[_one(c) for c in list(REMOTE_CLIENTS)])
    asyncio.run_coroutine_threadsafe(_all(), ws_loop)

def remote_state():
    return {"on": REMOTE["on"], "url": REMOTE["url"], "qr": REMOTE["qr"], "clients": len(REMOTE_CLIENTS)}

def _push_remote_state():
    push("remote_state", **remote_state())

def _push_feed_wish():
    """Tell the HUD whether any phone wants the camera feed (it sends no frames otherwise)."""
    push("remote_cmd", kind="feed", on=any(REMOTE_FEED.get(c, True) for c in REMOTE_CLIENTS))

def _clip(v, n):
    return "".join(ch for ch in str(v) if ch.isprintable())[:n]

def _age(key):
    t = REMOTE_LAST[key]
    return round(time.monotonic() - t, 1) if t else None

def remote_status(msg):
    """HUD -> phones: a small, cleaned-up status. Nothing from the HUD is passed on as it came."""
    REMOTE_LAST["status"] = time.monotonic()
    if not REMOTE_CLIENTS:
        return
    def num(k):
        try: return int(max(0, min(99999, float(msg.get(k) or 0))))
        except (TypeError, ValueError, OverflowError): return 0
    _remote_broadcast({"type": "status", "estop": bool(msg.get("estop")), "locked": bool(msg.get("locked")), "awake": bool(msg.get("awake")),
                       "view": _clip(msg.get("view", ""), 12), "jarvis": _clip(msg.get("jarvis", ""), 12), "mood": _clip(msg.get("mood", ""), 14),
                       "cam": bool(msg.get("cam")), "hand": bool(msg.get("hand")), "arm": bool(msg.get("arm")),
                       "lat": num("lat"), "fps": num("fps"), "say": _clip(msg.get("say", ""), 160)})

def remote_frame_in(msg):
    """HUD -> core: one small JPEG. Checked before it is passed on."""
    img = msg.get("img")
    if not REMOTE_CLIENTS or not isinstance(img, str) or len(img) > 100_000 or not img.startswith(JPEG_PREFIX):
        return
    if not B64_RE.fullmatch(img[len(JPEG_PREFIX):]):
        return
    def dim(k):
        try: return int(max(1, min(1280, float(msg.get(k) or 0))))
        except (TypeError, ValueError, OverflowError): return 0
    REMOTE_LAST["frame"] = time.monotonic()
    _remote_frame(img, dim("w"), dim("h"))

def remote_note_ack(msg):
    """HUD -> phones: the laptop showed note <id>."""
    _remote_broadcast({"type": "ack", "id": _clip(msg.get("id", ""), 16), "ok": True})

def _remote_ticker(gen):
    """Once a second: how old is what the phone is looking at. The phone adds its own clock on top, so no clock has to match another."""
    while REMOTE["on"] and REMOTE["gen"] == gen:
        time.sleep(1.0)
        if REMOTE_CLIENTS:
            _remote_broadcast({"type": "tick", "hud": bool(CLIENTS), "status_age": _age("status"), "frame_age": _age("frame")})

def handle_remote_message(ws, msg):
    """One validated message from a phone. Returns a reply dict for that phone, or None."""
    global ESTOP
    t = msg.get("type")
    if t == "ping":
        return {"type": "pong", "t": msg.get("t")}
    if t == "estop":                                   # only ever ON. Clearing a stop is done at the computer.
        ESTOP = True
        print("\n[ANIMUS]: E-STOP from the phone", flush=True)
        log.warning("remote: e-stop")
        push("estop", on=True)
        return {"type": "core_ack", "what": "estop", "hud": bool(CLIENTS)}
    if t == "lock":                                    # only ever ON. Unlocking is done at the computer.
        set_locked(True)
        log.info("remote: lock")
        return {"type": "core_ack", "what": "lock", "hud": bool(CLIENTS)}
    if t == "note":
        text = _clip(msg.get("text", ""), REMOTE_NOTE_MAX).strip()
        nid = _clip(msg.get("id", ""), 16)
        if not text:
            return None
        if not CLIENTS:
            return {"type": "ack", "id": nid, "ok": False, "reason": "The laptop HUD is not connected."}
        push("remote_cmd", kind="note", text=text, id=nid)      # the HUD only displays it
        return None
    if t == "feed":
        REMOTE_FEED[ws] = msg.get("on") is True
        _push_feed_wish()
        return None
    return {"type": "error", "reason": "not allowed"}

async def remote_ws(ws):
    ip = ws.remote_address[0] if ws.remote_address else "?"
    if _locked_out(ip):
        await ws.close(1008, "locked out")
        return
    if len(REMOTE_CLIENTS) >= REMOTE_MAX_CLIENTS:
        await ws.close(1013, "too many phones")
        return
    try:                                                # the first message has to be the secret, quickly
        msg = json.loads(await asyncio.wait_for(ws.recv(), REMOTE_AUTH_SECONDS))
        good = (isinstance(msg, dict) and msg.get("type") == "auth" and REMOTE["on"] and
                hmac.compare_digest(str(msg.get("token", "")).encode("utf-8", "ignore"), REMOTE["token"].encode()))
    except Exception:
        good = False
    if not good:
        _fail(ip)
        await ws.close(1008, "bad token")
        return
    REMOTE["fails"].pop(ip, None)
    REMOTE_CLIENTS.add(ws)
    REMOTE_FEED[ws] = True
    print(f"\n[ANIMUS REMOTE]: phone connected ({ip}).", flush=True)
    log.info("remote: phone connected %s", ip)
    _push_remote_state()
    _push_feed_wish()
    tokens, last = REMOTE_BURST, time.monotonic()
    try:
        await ws.send(json.dumps({"type": "welcome", "estop": ESTOP, "locked": LOCKED, "hud": bool(CLIENTS),
                                  "status_age": _age("status"), "frame_age": _age("frame")}))
        async for raw in ws:
            now = time.monotonic()
            tokens = min(REMOTE_BURST, tokens + (now - last) * REMOTE_RATE)
            last = now
            try:
                msg = json.loads(raw)
            except (ValueError, TypeError, RecursionError):
                continue
            if not isinstance(msg, dict):
                continue
            if tokens < 1 and msg.get("type") not in ("estop", "lock"):
                continue                                # too fast: dropped. A stop or a lock is never dropped.
            tokens = max(0.0, tokens - 1)
            reply = handle_remote_message(ws, msg)
            if reply:
                await ws.send(json.dumps(reply))
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        REMOTE_CLIENTS.discard(ws)
        REMOTE_FEED.pop(ws, None)
        REMOTE_BUSY.discard(ws)
        print("\n[ANIMUS REMOTE]: phone disconnected.", flush=True)
        _push_remote_state()
        _push_feed_wish()

def remote_start():
    """Start listening for phones. Call from any thread except the event loop's own. Returns (ok, message)."""
    if websockets is None or ws_loop is None:
        return False, "The WebSocket part is not running."
    if REMOTE["on"]:
        return True, ""
    ips = lan_ips() or ["127.0.0.1"]
    try:
        httpd = http.server.ThreadingHTTPServer(("0.0.0.0", REMOTE_HTTP_PORT), RemoteHandler)
    except OSError as e:
        return False, f"Port {REMOTE_HTTP_PORT} is busy ({e})."
    origins = [f"http://{ip}:{REMOTE_HTTP_PORT}" for ip in ips] + [f"http://localhost:{REMOTE_HTTP_PORT}", f"http://127.0.0.1:{REMOTE_HTTP_PORT}"]
    async def _serve():
        return await websockets.serve(remote_ws, "0.0.0.0", REMOTE_WS_PORT, origins=origins, max_size=4096, ping_interval=15, ping_timeout=10)
    try:
        server = asyncio.run_coroutine_threadsafe(_serve(), ws_loop).result(8)
    except Exception as e:
        httpd.server_close()
        return False, f"Could not open port {REMOTE_WS_PORT} ({e})."
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    token = secrets.token_urlsafe(6)
    url = f"http://{ips[0]}:{REMOTE_HTTP_PORT}/r/{token}"
    REMOTE_LAST.update(status=0.0, frame=0.0)
    REMOTE["gen"] += 1
    REMOTE.update(on=True, token=token, url=url, qr=remote_qr(url), http=httpd, ws=server, fails={})
    threading.Thread(target=_remote_ticker, args=(REMOTE["gen"],), daemon=True).start()
    print(f"\n[ANIMUS REMOTE]: ON. Open this on your phone (same Wi-Fi):\n    {url}", flush=True)
    log.info("remote: on")
    _push_remote_state()
    return True, url

def remote_stop():
    """Stop listening and drop every phone. Call from any thread except the event loop's own."""
    if not REMOTE["on"]:
        return
    REMOTE["on"] = False
    server, httpd = REMOTE["ws"], REMOTE["http"]
    REMOTE.update(token="", url="", qr="", http=None, ws=None)
    async def _close():
        server.close()
        await asyncio.gather(*[c.close(1001, "remote off") for c in list(REMOTE_CLIENTS)], return_exceptions=True)
        await server.wait_closed()
    try:
        asyncio.run_coroutine_threadsafe(_close(), ws_loop).result(8)
    except Exception:
        pass
    try:
        httpd.shutdown()
        httpd.server_close()
    except Exception:
        pass
    print("\n[ANIMUS REMOTE]: OFF.", flush=True)
    log.info("remote: off")
    _push_remote_state()
    _push_feed_wish()

def _remote_toggle(on):
    ok, msg = remote_start() if on else (True, remote_stop())
    if not ok:
        print(f"\n[ANIMUS REMOTE]: {msg}", flush=True)
        push("remote_state", on=False, url="", qr="", clients=0, error=str(msg))

# =====================================================================
# 6. SPEECH OUTPUT
# =====================================================================
def clean_for_speech(text, limit=600):
    t = re.sub(r"```.*?```", " code omitted. ", text, flags=re.S)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"[*_`#>~|]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > limit:
        cut = t[:limit]
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        t = cut[:end + 1] if end > 200 else cut
    return t

_warned_tts = False

# THE VOICE: calm and British, like a butler. Best to worst:
#   1. Piper (natural). Install it, download a British male voice such as en_GB-alan-medium, and set ANIMUS_PIPER_MODEL=/path/to/en_GB-alan-medium.onnx
#   2. espeak-ng with the British "received pronunciation" voice, slower and a little lower (sudo apt install espeak-ng alsa-utils)
#   3. plain espeak with its UK voice
# ANIMUS_VOICE, ANIMUS_VOICE_SPEED and ANIMUS_VOICE_PITCH change the espeak voice; ANIMUS_PIPER_RATE is the voice's sample rate (22050 for medium voices).
PIPER_MODEL = os.environ.get("ANIMUS_PIPER_MODEL", "")
PIPER_RATE = os.environ.get("ANIMUS_PIPER_RATE", "22050")
VOICE_SPEED = os.environ.get("ANIMUS_VOICE_SPEED", "148")
VOICE_PITCH = os.environ.get("ANIMUS_VOICE_PITCH", "32")

_PIPER_FLAG = {}

def _piper_raw_flag(piper):
    """Older Piper spells it --output_raw, newer ones --output-raw. Ask the program once which one it knows."""
    if piper not in _PIPER_FLAG:
        flag = "--output_raw"
        try:
            helptext = subprocess.run([piper, "--help"], capture_output=True, text=True, timeout=5)
            if "--output-raw" in (helptext.stdout + helptext.stderr) and "--output_raw" not in (helptext.stdout + helptext.stderr):
                flag = "--output-raw"
        except Exception:
            pass
        _PIPER_FLAG[piper] = flag
    return _PIPER_FLAG[piper]

def tts_plan():
    """(say command, play command, name) for the best voice installed, or None."""
    aplay = shutil.which("aplay")
    if not aplay:
        return None
    piper = shutil.which("piper")
    if piper and PIPER_MODEL and Path(PIPER_MODEL).is_file():
        return [piper, "--model", PIPER_MODEL, _piper_raw_flag(piper)], [aplay, "-q", "-r", PIPER_RATE, "-f", "S16_LE", "-t", "raw", "-"], "piper"
    ng = shutil.which("espeak-ng")
    old = shutil.which("espeak")
    exe = ng or old
    if not exe:
        return None
    voice = os.environ.get("ANIMUS_VOICE") or ("en-gb-x-rp" if ng else "en-uk")
    return [exe, "-v", voice, "-s", VOICE_SPEED, "-p", VOICE_PITCH, "--stdin", "--stdout"], [aplay, "-q"], "espeak-ng" if ng else "espeak"

def pump_audio(src, dst, chunk=2048):
    """Copy the synthesized speech to the speaker and tell the HUD how loud it is (for its waveform). Stops quietly if the speaker goes away."""
    first, last = True, 0.0
    read = getattr(src, "read1", None) or src.read
    while True:
        data = read(chunk)
        if not data:
            break
        try:
            dst.write(data)
            dst.flush()
        except (BrokenPipeError, OSError, ValueError):
            break
        body = data[44:] if first and data[:4] == b"RIFF" else data
        first = False
        now = time.monotonic()
        if CLIENTS and now - last >= 0.04 and len(body) >= 4:
            last = now
            try:
                samples = array.array("h", body[: len(body) // 2 * 2])
                rms = math.sqrt(sum(x * x for x in samples) / len(samples)) / 32768.0
                push("level", src="tts", v=round(min(1.0, (rms / 0.15) ** 0.6), 2))
            except Exception:
                pass

def speak(text):
    global _warned_tts
    print(f"\n[ANIMUS Answer]:\n{text}\n", flush=True)
    push("reply", text=text)
    spoken = clean_for_speech(text)
    if not spoken:
        push("state", state="idle")           # without this the HUD would stay on "thinking"
        return
    plan = tts_plan()
    if not plan:
        if not _warned_tts:
            _warned_tts = True
            print("[ANIMUS Core] No voice is installed, so replies are shown but not spoken (sudo apt install espeak-ng alsa-utils).")
        push("state", state="idle")           # same here: the reply is shown, so stop "thinking"
        return
    say_cmd, play_cmd, _name = plan
    push("state", state="speaking")
    try:
        pipe("tts", on=True)
        say = subprocess.Popen(say_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        play = subprocess.Popen(play_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        say.stdin.write((spoken + "\n").encode())
        say.stdin.close()
        pump_audio(say.stdout, play.stdin)
        try:
            play.stdin.close()
        except Exception:
            pass
        play.wait()
        say.wait()
    except Exception:
        pass
    finally:
        pipe("tts", on=False)
        push("state", state="idle")

# =====================================================================
# 7. LLM PROMPT AND ROUTING
# =====================================================================
SYS_PROMPT = (
    "You are ANIMUS, an advanced AI assistant powering a wearable interface. "
    "Inputs come from a Speech-to-Text system. Correct obvious phonetic errors or missing small words "
    "based on intent. Answer directly, clearly and concisely, in plain sentences with no markdown, "
    "because your reply is spoken aloud. "
    "Facts about yourself, to use when the user asks about Animus: "
    "Animus is a voice and vision assistant that tracks the user's hand with a camera (MediaPipe) in a browser HUD "
    "and can move a robotic hand over Bluetooth through an ESP32. "
    "Wake it by saying Hey Animus or Hey Jarvis, or by showing a peace sign. "
    "Gestures: a peace sign wakes or unlocks, an open palm held for 3 seconds locks, a fist is an instant emergency stop, "
    "thumbs up turns mirror mode on, thumbs down turns it off, and a shaka turns show mode on. "
    "Show mode has a pose runner, sequences and live motion recording, with a 2D hand and a 3D hand. "
    "Offline mode shows a 3D hand when the internet is down. "
    "The user can type a hand sign name like peace, fist, rock, shaka, love, ok, thumbs up or count to five, and the 2D hand and the robotic hand copy it. "
    "A hand-whip guard flashes the screen green and runs a slow wave if the hand moves up and down very fast. "
    "Voice commands include show the hand model, make a fist, open hand, peace, point, pinch, wave, mirror on, "
    "go to sleep, emergency stop, and remember that followed by a fact. "
    "If you do not know something about Animus, say so instead of guessing."
)

def system_prompt():
    now = datetime.now().strftime("%A %d %B %Y, %I:%M %p")
    facts = MEMORY["facts"]
    return (SYS_PROMPT + MOOD_STYLE.get(MOOD, "") + f" The current local date and time is {now}."
            + (" Things the user asked you to remember: " + "; ".join(facts) + "." if facts else ""))

COMPLEX_RE = re.compile(r"\b(explain|why|how|code|compare|analy[sz]e|derive|solve)\b")

def ask_llm(user_input):
    messages = list(HISTORY) + [{"role": "user", "content": user_input}]
    complex_q = len(user_input.split()) > 10 or COMPLEX_RE.search(user_input.lower())
    engines = (ask_gemini, ask_groq) if complex_q else (ask_groq, ask_gemini)
    reply = None
    for engine in engines:
        reply = engine(messages)
        if reply:
            break
    push("ai_status", ai=public_ai())
    if not reply:
        return ai_unavailable_message()
    HISTORY.append({"role": "user", "content": user_input})
    HISTORY.append({"role": "assistant", "content": reply})
    save_memory()
    return reply

# =====================================================================
# 8. ROBOT HAND CONTROL (presets first, Ollama JSON as fallback)
# =====================================================================
def _pose(**kw):
    return {k: kw.get(k, 0) for k in ("thumb", "index", "middle", "ring", "pinky")}

PRESETS = {
    "open": _pose(thumb=180, index=180, middle=180, ring=180, pinky=180),
    "fist": _pose(),
    "peace": _pose(index=180, middle=180),
    "point": _pose(index=180),
    "thumbs up": _pose(thumb=180),
    "pinch": _pose(thumb=90, index=90, middle=180, ring=180, pinky=180),
    "rock": _pose(index=180, pinky=180),
    "shaka": _pose(thumb=180, pinky=180),
    "love": _pose(thumb=180, index=180, pinky=180),
    "three": _pose(index=180, middle=180, ring=180),
    "four": _pose(index=180, middle=180, ring=180, pinky=180),
}
PRESET_WORDS = [("thumbs up", "thumbs up"), ("peace", "peace"), ("rock", "rock"), ("shaka", "shaka"), ("love", "love"),
                ("point", "point"), ("pinch", "pinch"), ("three", "three"), ("four", "four"),
                ("fist", "fist"), ("close", "fist"), ("open", "open"), ("release", "open")]
HAND_RE = re.compile(r"\b(hand|finger|fingers|servo|pinch|fist|thumbs up|peace sign)\b")
QUESTION_RE = re.compile(r"^(what|how|why|who|when|where|which|can you|could you|do you|does|is|are|explain|tell me|describe)\b")
HAND_CONTROL_PROMPT = (
    "You are the Robotic Hand Controller for ANIMUS. Translate the user's request into servo angles. "
    "Return ONLY JSON with integer keys thumb, index, middle, ring, pinky; each 0 (fully closed) to "
    "180 (fully open)."
)

def hand_command(text):
    if ESTOP:
        return "Emergency stop is active. Press resume on the HUD first."
    t = text.lower()
    angles = next((PRESETS[p] for w, p in PRESET_WORDS if re.search(rf"\b{w}\b", t)), None)
    pipe("route", provider="hand" if angles is not None else "ollama", model="" if angles is not None else OLLAMA_MODEL)
    if angles is None:
        if requests is None:
            return "I need the requests package to ask the local hand model. Run pip install requests."
        print(f"[ANIMUS Robot Core] Ollama ({OLLAMA_MODEL})...", flush=True)
        try:
            res = requests.post(OLLAMA_URL, timeout=60, json={
                "model": OLLAMA_MODEL, "stream": False, "format": "json",
                "options": {"temperature": 0.1},
                "prompt": f"{HAND_CONTROL_PROMPT}\nCommand: {text}"})
            res.raise_for_status()
            angles = clamp_angles(json.loads(res.json().get("response", "{}")))
        except Exception as e:
            return f"The local hand model is not answering ({type(e).__name__}). Is Ollama running?"
    if not angles:
        return "I could not work out that hand pose."
    push("hand_command", angles=angles)
    return "Hand pose sent."

# =====================================================================
# 9. COMMAND DISPATCHER
# =====================================================================
SHUTDOWN_RE = re.compile(r"^(shut ?down|power off|quit|exit) animus$")
# Things only the HUD can do. Spoken through this microphone they used to fall through to the AI ("go to sleep" got a chat answer,
# "show camera" got "Vision feed already active"), so they are handed to the HUD, which runs its own command handler.
HUD_RE = re.compile(
    r"^(?:(?:hey|hi|ok|okay) )?(?:(?:animus|jarvis) )?(?:please )?(?:"
    r"go to sleep|go to bed|sleep|sleep now|sleep mode|standby|stand by|good night"
    r"|(?:enter |start |turn on |activate |switch to |go to )?(?:jarvis|assistant|voice) mode(?: on)?|jarvis|animus|jarvis on"
    r"|(?:exit|leave|stop|end|turn off|cancel|close) (?:jarvis|assistant|voice) mode|jarvis off"
    r"|wake up|wake|wakeup|come online"
    r"|(?:show|open|display|bring up|turn on|see|hide|close|dismiss|turn off|remove) (?:me )?(?:the |my )?(?:camera|cam|camera feed|video feed|live feed)"
    r"|(?:i need|i want|give me|let me see) (?:the |my )?(?:camera|cam)(?: feed| back)?"
    r"|(?:(?:be|get|feel|act|go|turn|switch to|change to|put on|enter|start|use) (?:a |the |more )?(?:bit |little )?(?:precision|precise|focus|focused|experiment|experimental|sandbox|caution|cautious|guarded|careful|brief|quiet|minimal|sleepy|drowsy|tired|curious|bored|normal|neutral|calm|playful|silly|mad|angry|grumpy|nervous|anxious|scared)(?: mood| mode| now| please| again)?)|(?:precision|precise|focus|focused|experiment|experimental|sandbox|caution|cautious|guarded|careful|brief|quiet|minimal|sleepy|drowsy|tired|curious|bored|normal|neutral|calm|playful|silly|mad|angry|grumpy|nervous|anxious|scared) (?:mood|mode)|calm|playful|mad|angry|grumpy|sleepy|drowsy|tired|normal|neutral|silly|nervous|anxious|scared|curious|bored|calm down|snap out of it|lighten up|have fun|keep it (?:short|brief)|(?:stay|keep|remain) (?:in )?(?:a |the )?(?:precision|precise|experiment|caution|cautious|brief|calm|playful|mad|angry|grumpy|sleepy|normal|nervous|curious|bored)(?: mood| mode)?|status|readout|system status|confirm|(?:start |run |begin |give me |show me )?(?:a |the )?(?:short |quick |full |long )?(?:demo|tour|walkthrough)(?: mode)?|show off|show me everything|(?:stop|end|exit|quit) (?:the )?(?:demo|tour|walkthrough)|be yourself|be natural|act natural|auto(?:matic)? mood(?: on| off)?|mood swings (?:on|off)|stop changing moods?|no mood swings|(?:go|move|be|get) (?:slower|faster)|slow down|speed up|slower|faster|take it slow|ease off|too fast|pick up the pace|hurry up|be gentle|gentle mode|go gentle|be strong|full strength|full power|(?:what|how) (?:is )?(?:the )?(?:speed limit|grip limit)|how fast|how strong|(?:follow|watch|track) (?:my |the )?(?:cursor|mouse)|(?:stop (?:following|watching|tracking)|(?:do not|dont) (?:follow|watch|track)|ignore) (?:my |the )?(?:cursor|mouse)"
    r"|sounds? (?:on|off)|(?:what|which) mood(?: are you in| are you| is it)?|how are you feeling"
    r"|thanks|thank you|good job|well done|nice work|great job|good morning|good afternoon|good evening|goodbye|bye|hello|hi|hey"
    r"|(?:mirror|mirroring)(?: on| off| mode)?|(?:start|stop|turn on|turn off|enable|disable) mirror(?:ing)?(?: mode)?"
    r"|(?:mirror(?: me| my hand| my movements)?|follow my hand|copy my hand|(?:show|open|display|turn on|bring up) (?:me )?(?:the |my )?(?:camera|cam))"
    r" for (?:about |around )?(?:\d+|half a|forty five|fifteen|twenty|thirty|sixty|three|four|five|two|one|ten|an?) ?(?:seconds?|secs?|minutes?|mins?)"
    r")(?: now| please| animus| jarvis)?$")
VISION_RE = re.compile(r"\b(open|launch|start|show)\b.*\b(vision|camera)\b|^(vision|camera)$")
ESTOP_RE = re.compile(r"\b(emergency stop|e ?stop)\b")
_MODEL = r"(hand model|model|2 ?d|two ?d|ghost|virtual hand|twin|hand view)"
SHOW_MODEL_RE = re.compile(rf"\b(show|display|open|bring up|turn on)\b.*\b{_MODEL}\b")
HIDE_MODEL_RE = re.compile(rf"\b(hide|close|remove|dismiss|turn off)\b.*\b{_MODEL}\b")
AI_CHECK_RE = re.compile(r"\b(test|check)\b.*\b(ai|api|keys?)\b")
TIME_RE = re.compile(r"^(what time is it|what time is|what time|time)( now)?$")
REMEMBER_RE = re.compile(r"^\s*(?:please\s+)?remember(?:\s+that)?\s+(.+?)[.!?]*\s*$", re.I)

def is_estop_request(cmd):
    """True for "emergency stop", "e stop" and friends. A long QUESTION that merely mentions it ("how does the emergency stop work") is not an order to stop."""
    return bool(ESTOP_RE.search(cmd)) and not (QUESTION_RE.match(cmd) and len(cmd.split()) > 4)

def process_command(text, typed=False):
    global RUNNING, ESTOP
    if len(text.strip()) < 2:
        return None
    cmd = re.sub(r"[^\w\s]", "", text.lower()).strip()
    print("\n==========================================")
    print(f"[INPUT RECEIVED]: '{text}'")
    print("==========================================", flush=True)
    log.info("command: %s", text)
    push("transcript", text=text)
    push("state", state="thinking")
    pipe("stt", text=text[:90], via="typed" if typed else "voice")

    if SHUTDOWN_RE.match(cmd) or (typed and cmd in ("shutdown", "quit", "exit")):
        RUNNING = False
        return "Shutting down ANIMUS systems."
    if is_estop_request(cmd):
        ESTOP = True
        pipe("route", provider="safety")
        push("estop", on=True)
        return "Emergency stop sent."
    if HIDE_MODEL_RE.search(cmd):
        push("ghost", on=False)
        return "Hiding the hand model."
    if SHOW_MODEL_RE.search(cmd):
        push("ghost", on=True)
        return "Showing the hand model."
    if AI_CHECK_RE.search(cmd):
        return "AI check: " + ". ".join(run_ai_check()) + "."
    m = REMEMBER_RE.match(text)
    if m:
        fact = m.group(1)[:200]
        if fact not in MEMORY["facts"]:
            MEMORY["facts"] = (MEMORY["facts"] + [fact])[-50:]
            save_memory()
        return "Got it. I will remember that."
    if cmd in ("what do you remember", "what do you know about me"):
        return ("I remember: " + "; ".join(MEMORY["facts"]) + ".") if MEMORY["facts"] else "I have nothing saved yet."
    if cmd in ("forget everything", "forget all"):
        MEMORY["facts"].clear()
        HISTORY.clear()
        save_memory()
        return "Memory cleared."
    if not CLIENTS and cmd in ("status", "system status"):      # with the HUD connected it answers, with the finger angles, speed and grip
        return f"All core systems nominal. HUD {'connected' if CLIENTS else 'not connected'}. {ai_summary()}."
    if TIME_RE.match(cmd):
        return f"The current time is {time.strftime('%I:%M %p')}."
    if CLIENTS and HUD_RE.match(cmd):
        pipe("route", provider="hud")
        push("hud_command", text=text)
        return None                      # the HUD answers; handle_text then sets the state back to idle
    if VISION_RE.search(cmd):
        if CLIENTS:
            return "Vision feed already active."
        ok = launch(["garcon-url-handler", HUD_URL], ["xdg-open", HUD_URL])
        return "Dispatching vision interface." if ok else f"Could not open a browser. Visit {HUD_URL}"
    if cmd in PRESETS or cmd.replace(" sign", "") in PRESETS or (HAND_RE.search(cmd) and not QUESTION_RE.match(cmd)):
        return hand_command(text)
    pipe("route", provider="core")
    return ask_llm(text)

def handle_text(text, typed=False):
    try:
        reply = process_command(text, typed)
    except Exception as e:                # one bad command must never stop the assistant
        log.exception("command failed")
        reply = f"Something went wrong running that command ({type(e).__name__}). It is in animus.log."
    if reply:
        speak(reply)
    else:
        push("state", state="idle")

# =====================================================================
# 10. VOICE STACK (loaded only when its packages are installed)
# =====================================================================
# What Whisper invents out of near-silence. Matched on the words only (no punctuation or capitals), and only when the model itself was unsure,
# so a real "thank you" or "bye" spoken clearly after the wake word still gets through.
HALLUCINATIONS = {"thank you", "thanks", "thanks for watching", "thank you for watching", "you", "bye", "okay", "ok", "like and subscribe"}
WAKE_PREFIX_RE = re.compile(r"^\s*(?:(?:hey|hi|ok|okay)[ ,]+)?(?:jarvis|animus)\b[ ,.!?:;-]*", re.I)

def silence_stderr():
    sys.stderr.flush()
    devnull = os.open(os.devnull, os.O_WRONLY)
    old = os.dup(2)
    os.dup2(devnull, 2)
    os.close(devnull)
    return old

def restore_stderr(old):
    sys.stderr.flush()
    os.dup2(old, 2)
    os.close(old)

_alsa_handler = None

def quiet_alsa():
    """Hide the harmless ALSA warnings that flood the terminal on Linux."""
    global _alsa_handler
    try:
        proto = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p)
        _alsa_handler = proto(lambda *a: None)
        ctypes.cdll.LoadLibrary("libasound.so.2").snd_lib_error_set_handler(_alsa_handler)
    except Exception:
        pass

class Voice:
    def __init__(self):
        quiet_alsa()
        import numpy as np
        import pyaudio
        import openwakeword
        from openwakeword.model import Model
        from faster_whisper import WhisperModel
        self.np = np
        openwakeword.utils.download_models(["hey_jarvis"])
        print("[ANIMUS Core] Loading Faster-Whisper base.en...")
        self.whisper = WhisperModel("base.en", device="cpu", compute_type="int8")
        self.oww = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
        old = silence_stderr()
        try:
            self.pa = pyaudio.PyAudio()
            idx = int(os.environ["MIC_INDEX"]) if os.environ.get("MIC_INDEX") else int(self.pa.get_default_input_device_info()["index"])
            self.mic = self.pa.open(format=pyaudio.paInt16, channels=1, rate=RATE, input=True,
                                    input_device_index=idx, frames_per_buffer=CHUNK)
        finally:
            restore_stderr(old)

    def read(self):
        raw = self.mic.read(CHUNK, exception_on_overflow=False)
        if CLIENTS:                                         # the HUD draws this as the live waveform (about 12 times a second)
            try:
                push("level", src="mic", v=round(min(1.0, (self.rms(raw) / 0.12) ** 0.6), 2))
            except Exception:
                pass
        return raw

    def rms(self, raw):
        a = self.np.frombuffer(raw, dtype=self.np.int16).astype(self.np.float32) / 32768.0
        return float(self.np.sqrt(self.np.mean(a ** 2))) if a.size else 0.0

    def ambient(self, seconds=1.0):
        vals = [self.rms(self.read()) for _ in range(int(RATE / CHUNK * seconds))]
        return float(self.np.median(vals))

    def drain(self):
        time.sleep(0.2)
        while self.mic.get_read_available() > 0:
            self.read()
        self.oww.reset()

    def score(self, raw):
        self.oww.predict(self.np.frombuffer(raw, dtype=self.np.int16))
        return max((float(b[-1]) for b in self.oww.prediction_buffer.values() if len(b)), default=0.0)

    def record(self, silence_rms):
        frames, silent = [], 0
        max_silent = int(RATE / CHUNK * 0.8)
        for _ in range(int(RATE / CHUNK * 10)):
            data = self.read()
            frames.append(data)
            silent = silent + 1 if self.rms(data) < silence_rms else 0
            if len(frames) > int(RATE / CHUNK * 1.0) and silent >= max_silent:
                break
        return b"".join(frames)

    def transcribe(self, raw):
        np = self.np
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak < 0.02:                   # basically silence: do not let Whisper hallucinate
            return ""
        audio = audio * min(10.0, 0.9 / peak)
        segments, _ = self.whisper.transcribe(
            audio, language="en", beam_size=5, initial_prompt="Voice commands for an assistant named ANIMUS.",
            vad_filter=True, vad_parameters=dict(min_silence_duration_ms=400), condition_on_previous_text=False)
        segs = [s for s in segments if s.no_speech_prob < 0.6]
        text = " ".join(s.text.strip() for s in segs).strip()
        words = re.sub(r"[^\w\s]", "", text.lower()).strip()
        unsure = bool(segs) and (sum(s.avg_logprob for s in segs) / len(segs) < -0.7 or peak < 0.08)
        if words in HALLUCINATIONS and unsure:
            return ""
        # the recording starts right after the wake word, so the tail of "Hey Jarvis" is often transcribed too: drop it, unless it is all there is
        stripped = WAKE_PREFIX_RE.sub("", text, count=1).strip()
        return stripped if stripped else text

    def close(self):
        try:
            self.mic.stop_stream(); self.mic.close(); self.pa.terminate()
        except Exception:
            pass

def keyboard_line():
    try:
        if select.select([sys.stdin], [], [], 0.0)[0]:
            return sys.stdin.readline().strip()
    except (OSError, ValueError):
        pass
    return None

def next_typed():
    t = keyboard_line()
    if not t and not COMMANDS.empty():
        t = COMMANDS.get_nowait()
    return t

def locked_tick():
    """While locked, ignore voice and HUD input. Typing `unlock` in the terminal still works."""
    WAKE_EVENT.clear()
    while not COMMANDS.empty():
        COMMANDS.get_nowait()
    t = keyboard_line()
    if t and t.strip().lower() == "unlock":
        set_locked(False)
        return True
    return False

def text_loop():
    print("[INFO]: Text-only mode. Use the HUD input or type here + ENTER. Ctrl+C to quit.\n")
    while RUNNING:
        if LOCKED:
            locked_tick()
        else:
            t = next_typed()
            if t:
                handle_text(t, typed=True)
        time.sleep(0.05)

def voice_loop(v):
    speak("ANIMUS online and listening.")
    v.drain()
    ambient = v.ambient()
    silence_rms = max(0.004, ambient * 2.5)
    print(f"[ANIMUS Core] Ambient RMS {ambient:.4f} -> silence threshold {silence_rms:.4f}")
    print("[INFO]: Say 'Hey Jarvis', hold a peace sign in the HUD, or type a prompt + ENTER.\n")
    while RUNNING:
        if LOCKED:
            v.read()
            if locked_tick():
                v.drain()
            continue
        typed = next_typed()
        if typed:
            handle_text(typed, typed=True)
            v.drain()
            continue
        score = v.score(v.read())
        print(f"\r[Listening...] Wake Score: {score:.4f}   ", end="", flush=True)
        if score > WAKE_THRESHOLD or WAKE_EVENT.is_set():
            pipe("wake", via="gesture" if WAKE_EVENT.is_set() else "voice")
            WAKE_EVENT.clear()
            print(f"\n\n⚡ [ANIMUS]: Wake! (score {score:.3f}) Listening...", flush=True)
            v.oww.reset()
            push("state", state="listening")
            raw = v.record(silence_rms)
            push("state", state="thinking")
            text = v.transcribe(raw)
            if text and time.time() - BROWSER_VOICE_AT < 6:
                print("[ANIMUS Core] Browser already handled this command, skipping duplicate.")
                text = ""
            if text:
                handle_text(text)
            else:
                pipe("stt", text="", via="voice")
                push("state", state="idle")
            v.drain()

# =====================================================================
# 11. MAIN
# =====================================================================
def _stop(*_):
    global RUNNING
    RUNNING = False

def main():
    args = set(sys.argv[1:])
    if "--check" in args:
        discover_models()
        print("\n== AI check ==")
        for line in run_ai_check():
            print(line)
        for name, err in IMPORT_ERRORS.items():
            if name in ("groq", "google.genai"):
                print(f"({name} import problem: {err})")
        return
    if websockets is None:
        print("The websockets package is missing, so the HUD cannot connect.\n  pip install websockets\n"
              f"({IMPORT_ERRORS.get('websockets', '')})")
        sys.exit(1)
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    print("=======================================================")
    print("  PROJECT ANIMUS v3.3: VOICE + HUD BRIDGE              ")
    print("=======================================================")
    discover_models()
    load_memory()
    start_http()
    start_ws()
    if "--remote" in args or os.environ.get("ANIMUS_REMOTE") == "1":
        remote_start()
    print(f"[ANIMUS Core] HUD: {HUD_URL}   WS: ws://localhost:{WS_PORT}   Health: {HUD_URL.rsplit('/', 1)[0]}/health")
    log.info("started")

    voice = None
    if "--no-voice" not in args:
        try:
            voice = Voice()
        except Exception as e:
            print(f"[ANIMUS Core] Voice is off ({type(e).__name__}: {e}).\n"
                  "              Continuing in text-only mode. Install the audio packages from requirements.txt to turn voice on.")
            log.warning("voice unavailable: %s", e)
    try:
        if voice:
            voice_loop(voice)
        else:
            text_loop()
    except KeyboardInterrupt:
        pass
    finally:
        print("\n[ANIMUS Core] Stopping...")
        remote_stop()
        save_memory()
        if voice:
            voice.close()
        print("[ANIMUS Core] Systems offline.")

if __name__ == "__main__":
    main()
