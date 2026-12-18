"""Session-local control of a single owned llama-server. No shell or client-supplied commands."""
import http.client
import json
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path

from flask import Response, jsonify, request

RUNTIME = Path(__file__).resolve().parents[1] / 'runtime'
MODELS = {
    "med": ("MedGemma 2", "ls-gemma", 8083, "medgemma-2-e4b"),
    "qwen": ("Qwen4", "ls-qwen", 8080, "qwen4-35b-uncensored"),
    "openmed": ("OpenMed MedVL", "ls-qwenmed", 8082, "openmed-medvl"),
}


def command(key):
    _, launcher, port, alias = MODELS[key]
    bundled = RUNTIME / "llama" / "llama-server"
    binary = str(bundled) if bundled.is_file() else shutil.which("llama-server")
    path = RUNTIME / "launchers" / launcher
    if not path.is_file():
        path = Path.home() / "bin" / launcher
    if not binary or not path.is_file():
        raise ValueError(f"Install llama-server and check ~/bin/{launcher}.")
    args = shlex.split(path.read_text().replace("\\\n", " "), comments=True)
    if args[:1] == ["exec"]:
        args.pop(0)
    if not args or args.pop(0) != "llama-server":
        raise ValueError(f"Unsupported launcher format in {launcher}.")
    for flag, expected in [("--host", "127.0.0.1"), ("--port", str(port)), ("--alias", alias)]:
        if args.count(flag) != 1 or args[args.index(flag)+1:args.index(flag)+2] != [expected]:
            raise ValueError(f"Check {flag} in {launcher}. Expected {expected}.")
    for flag in ("-m", "--mmproj"):
        index = args.index(flag) + 1
        asset = Path(args[index].replace("$HOME/", str(Path.home())+"/")).expanduser()
        if not asset.is_file():
            raise ValueError(f"Missing {asset.name} for {launcher}.")
        args[index] = str(asset)
    # Reduce memory use on this Mac without changing the user's terminal launchers.
    if "-c" in args:
        args[args.index("-c")+1] = "8192"
    if "--parallel" not in args:
        args.extend(["--parallel", "1"])
    return [binary, *args]


def probe(key):
    _, _, port, alias = MODELS[key]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        conn.request("GET", "/v1/models")
        response = conn.getresponse()
        if response.status == 503:
            return "loading"
        if response.status != 200:
            return "conflict"
        models = json.loads(response.read(262144))["data"]
        return "ready" if any(item["id"] == alias for item in models) else "conflict"
    except ConnectionRefusedError:
        return "off"
    except (OSError, http.client.HTTPException, KeyError, ValueError, TypeError):
        return "conflict"
    finally:
        conn.close()


class Manager:
    def __init__(self):
        self.automatic = True
        self.child = None
        self.lock = threading.Lock()
        self.activity = ""
        self.closed = False
        self.failure = {}

    def reap(self):
        if self.child:
            key, process = self.child
            code = process.poll()
            if code is not None:
                self.failure[key] = f"Server exited ({code}). Check the launcher and available memory."
                self.child = None

    def stop(self):
        if self.child:
            _, process = self.child
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            self.child = None

    def close(self):
        self.closed = True
        self.stop()

    def prepare(self, key, manual=False):
        self.reap()
        status = probe(key)
        owned = self.child and self.child[0] == key
        if status == "conflict" and not owned:
            raise ValueError(f"Port {MODELS[key][2]} is occupied or has a different model.")
        if not manual and not self.automatic and status == "off" and not owned:
            raise ValueError("Manual mode is on. Start this model in Manage models.")
        argv = command(key) if status == "off" and not owned else None
        if self.child and not owned and (manual or self.automatic):
            self.stop()
        if argv:
            if self.closed or probe(key) != "off":
                raise ValueError("Service changed while starting. Refresh and retry.")
            self.failure.pop(key, None)
            process = subprocess.Popen(argv, cwd=Path(argv[0]).parent, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, start_new_session=True)
            self.child = (key, process)
            if self.closed:
                self.stop()
                raise ValueError("Workbench is shutting down.")
        return status

    def snapshot(self):
        if self.lock.acquire(False):
            try:
                self.reap()
            finally:
                self.lock.release()
        rows = []
        for key, (name, launcher, port, alias) in MODELS.items():
            status = probe(key)
            child = self.child
            owned = bool(child and child[0] == key and child[1].poll() is None)
            if owned and status in ("off", "conflict"):
                status = "loading"
            rows.append(dict(key=key, name=name, port=port, alias=alias, launcher=launcher,
                             status=status, owned=owned, error=self.failure.get(key) if status=="off" else None))
        return dict(automatic=self.automatic, activity=self.activity, models=rows)

    def stream(self, key, body):
        name, _, port, alias = MODELS[key]
        conn = None
        try:
            self.activity = f"Preparing {name}"
            status = self.prepare(key)
            deadline = time.monotonic() + 180
            while status != "ready":
                yield b": loading\n\n"
                time.sleep(0.6)
                self.reap()
                status = probe(key)
                if status == "off" and not self.child:
                    raise ValueError(self.failure.get(key, "Model server stopped."))
                if time.monotonic() >= deadline:
                    raise ValueError(f"{name} did not become ready within 180 seconds.")
            self.activity = f"Running {name}"
            yield b": ready\n\n"
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
            body.update(model=alias, stream=True)
            conn.request("POST", "/v1/chat/completions", json.dumps(body),
                         {"Content-Type": "application/json"})
            upstream = conn.getresponse()
            if upstream.status != 200:
                raise ValueError(f"{name} returned HTTP {upstream.status}.")
            for line in upstream:
                if line.strip() == b"data: [DONE]":
                    break
                yield line
            else:
                raise ValueError("Model stream ended before completion.")
        except (OSError, http.client.HTTPException, ValueError, IndexError) as error:
            message = str(error) if isinstance(error, ValueError) else f"{name} connection or launcher failed."
            yield ("data: "+json.dumps({"error":message})+"\n\n").encode()
            return
        finally:
            if conn:
                conn.close()
            if self.automatic and self.child and self.child[0] == key:
                self.activity = f"Releasing {name}"
                self.stop()
            self.activity = ""
            self.lock.release()
        # The next feedback stage may start as soon as the browser sees DONE.
        yield b"data: [DONE]\n\n"


def register_models(app):
    manager = Manager()
    app.extensions["local_models"] = manager

    @app.get("/models")
    def models_page():
        return app.send_static_file("models.html")

    @app.route("/api/models", methods=["GET", "POST"])
    def models_api():
        if (request.remote_addr not in ("127.0.0.1", "::1") or
                request.host.split(":")[0] not in ("127.0.0.1", "localhost")):
            return jsonify(error="Use the local loopback address."), 403
        if request.method == "GET":
            return jsonify(manager.snapshot())
        if (request.headers.get("Origin") != request.host_url.rstrip("/") or
                request.headers.get("X-GeoVIRA") != "workbench" or not request.is_json):
            return jsonify(error="Use the local workbench controls."), 403
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="Invalid request."), 400
        action, key = body.get("action"), body.get("key")
        if action != "mode" and (not isinstance(key, str) or key not in MODELS):
            return jsonify(error="Unknown model."), 400
        if not manager.lock.acquire(False):
            return jsonify(error="Model in use. Wait for the active operation."), 409
        streaming = False
        try:
            manager.reap()
            if action == "chat" and key in ("med", "qwen") and isinstance(body.get("messages"), list):
                params = {k: body[k] for k in ("messages","temperature","top_p","max_tokens","chat_template_kwargs") if k in body}
                response = Response(manager.stream(key, params), mimetype="text/event-stream")
                response.headers["Cache-Control"] = "no-store"
                streaming = True
                return response
            if action == "mode" and isinstance(body.get("automatic"), bool):
                manager.automatic = body["automatic"]
            elif action == "start":
                manager.activity = "Starting "+MODELS[key][0]
                manager.prepare(key, manual=True)
            elif action == "stop" and manager.child and manager.child[0] == key:
                manager.activity = "Stopping "+MODELS[key][0]
                manager.stop()
            else:
                return jsonify(error="Unsupported action or server started outside this app."), 400
            return jsonify(ok=True)
        except (OSError, ValueError, IndexError) as error:
            return jsonify(error=str(error)), 409
        finally:
            if not streaming:
                manager.activity = ""
                manager.lock.release()
