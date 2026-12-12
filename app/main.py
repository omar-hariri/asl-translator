"""Local camera inference service. The browser owns video capture and editing."""
import argparse
import json
import os
import secrets
import subprocess
import traceback
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np

from app.predictor import classify
from app.stability import StabilityFilter
from app.tts import speak

WEB = Path(__file__).resolve().parent
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}


def suggest(text):
    model = os.getenv("ASL_OLLAMA_MODEL")
    if not model:
        return ""
    payload = {"model": model, "stream": False,
               "system": "Correct spelling of English fingerspelling. Reply only with corrected text.",
               "prompt": text, "options": {"num_predict": 128}}
    request = Request("http://127.0.0.1:11434/api/generate", json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=12) as response:
        return json.load(response)["response"].strip()[:500]


def minimize_window(title):
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    user = ctypes.windll.user32
    user.GetForegroundWindow.restype = wintypes.HWND
    window = user.GetForegroundWindow()
    if not window:
        return False
    handle = wintypes.HWND(window)
    caption = ctypes.create_unicode_buffer(512)
    user.GetWindowTextW(handle, caption, len(caption))
    if title not in caption.value:
        return False
    return bool(user.ShowWindowAsync(handle, 6))  # SW_MINIMIZE


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_bytes(self, data, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, data):
        self.send_bytes(json.dumps(data).encode(), "application/json")

    def do_GET(self):
        if self.path not in ASSETS:
            return self.send_error(404)
        name, mime = ASSETS[self.path]
        data = (WEB / name).read_bytes()
        if self.path == "/":
            data = data.replace(b"<title>Cortex ASL</title>", f"<title>{self.server.title}</title>".encode())
        self.send_bytes(data, mime + "; charset=utf-8")

    def do_POST(self):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != host or self.headers.get("Origin") != "http://" + host:
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1500000:
                return self.send_error(413)
            body = self.rfile.read(size)
            if self.path == "/frame":
                with self.server.frame_lock:
                    return self.process_frame(body)
            text = body.decode().strip()
            if not text or len(text) > 500:
                return self.send_error(400)
            if self.path == "/minimize":
                return self.send_json({"minimized": minimize_window(self.server.title)})
            if self.path == "/exit":
                self.send_json({"closed": True})
                self.server.shutdown()
                return
            if self.path == "/suggest":
                return self.send_json({"suggestion": suggest(text)})
            if self.path == "/play" and os.name == "nt":
                # Camera dwell clicks do not grant browser audio activation.
                import winsound

                audio, _ = self.server.voice.submit(speak, text, offline=True).result()
                winsound.PlaySound(audio, winsound.SND_MEMORY)
                return self.send_json({"played": True})
            if self.path == "/speak":
                audio, mime = self.server.voice.submit(speak, text, offline=True).result()
                return self.send_bytes(audio, mime)
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            traceback.print_exc()
            self.send_error(500)

    def process_frame(self, body):
        mode = self.headers.get("Model")
        session = self.headers.get("Session")
        if mode not in ("forest", "image") or not session:
            return self.send_error(400)
        frame = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return self.send_error(400)
        if self.server.session != (session, mode):
            self.server.session = (session, mode)
            threshold = 0.45 if mode == "forest" else 0.75
            self.server.stability = StabilityFilter(window=7, min_conf=threshold)
        tracking_only = self.headers.get("Tracking") == "only"
        result = classify(frame, mode, tracking_only) or {"letter": None, "confidence": 0, "box": None}
        result["accepted"] = self.server.stability.update(result["letter"], result["confidence"])
        self.send_json(result)


def open_camera_window(url):
    if os.name == "nt":
        profile = Path(os.environ["LOCALAPPDATA"]) / "CortexASL" / "Browser"
        for folder in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            root = Path(os.environ.get(folder, ""))
            for relative in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
                browser = root / relative
                if browser.is_file():
                    subprocess.Popen([str(browser), f"--user-data-dir={profile}",
                                      "--no-first-run", "--no-default-browser-check",
                                      "--start-maximized", f"--app={url}"])
                    return
    webbrowser.open(url)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=1) as voice, ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.frame_lock = Lock()
        server.voice = voice
        server.session = None
        server.title = "Cortex ASL - " + secrets.token_hex(4)
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Cortex ASL   {url}   Ctrl+C to exit", flush=True)
        if not args.no_browser:
            open_camera_window(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
