"""Loopback-only research dashboard with explicit experiment and package APIs."""
import base64
from dataclasses import asdict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Lock
import uuid
import zipfile

from axiom.auditing import FILES, check_trace, exhaust, verify_package
from axiom.compiler import compile_program
from axiom.quantisation import decode, encode, load as load_decoder
from axiom.router import MODULES, Router, VARIANTS
from axiom.runtime import ROOT
from datasets import load
from environments import episode

UI = ROOT / "dashboard"
STATE = ROOT / "dashboard-state"
PACKAGE_FILES = FILES | {"manifest.json"}
STATIC = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/lab": ("lab.html", "text/html"), "/lab.css": ("lab.css", "text/css"),
          "/lab.js": ("lab.js", "text/javascript"),
          "/studio": ("studio.html", "text/html"), "/studio.css": ("studio.css", "text/css"),
          "/studio.js": ("studio.js", "text/javascript"),
          "/courier": ("courier.html", "text/html"), "/courier.css": ("courier.css", "text/css"),
          "/courier.js": ("courier.js", "text/javascript"),
          "/app.js": ("app.js", "text/javascript")}


class ExperimentManager:
    def __init__(self):
        self.lock = Lock()
        self.job = None
        self.process = None

    def start(self):
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                raise ValueError("a workbench experiment is already training")
            if shutil.disk_usage(ROOT).free < 150_000_000:
                raise ValueError("smoke run requires 150 MB of free disk space")
            self.job = "workbench-" + uuid.uuid4().hex[:10]
            STATE.mkdir(exist_ok=True)
            output = ROOT / "reports" / self.job
            command = [sys.executable, "-m", "axiom", "benchmark", "--profile", "smoke",
                       "--output", str(output)]
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            with (STATE / (self.job + ".log")).open("wb") as journal:
                self.process = subprocess.Popen(command, stdout=journal, stderr=subprocess.STDOUT,
                                                cwd=ROOT, creationflags=flags)
            return {"id": self.job, "status": "training"}

    def status(self):
        with self.lock:
            if self.process is None:
                return None
            code = self.process.poll()
            result = {"id": self.job, "status": "training" if code is None else
                      "complete" if code == 0 else "failed"}
            if result["status"] == "failed":
                journal = STATE / (self.job + ".log")
                with journal.open("rb") as stream:
                    stream.seek(max(0, journal.stat().st_size - 1024))
                    result["error"] = stream.read().decode("utf-8", errors="replace")
            return result


EXPERIMENTS = ExperimentManager()


def models():
    # The original workbench consumes AXM1 decoders. AXG1 has its own input contract.
    candidates = [x for x in (ROOT / "exports").glob("*/manifest.json")
                  if (x.parent / "decoder.axm").is_file()]
    candidates += list((ROOT / "reports").glob("*/seed-*/axiom-nano/manifest.json"))
    candidates += list(STATE.glob("*/manifest.json"))
    return {x.parent.relative_to(ROOT).as_posix(): x.parent for x in sorted(candidates)}


@lru_cache(maxsize=8)
def load_record(path, modified):
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    return value if value.get("protocol") == "axiom-bounded-hybrid-v1" else None


def records():
    result = {}
    for path in sorted((ROOT / "reports").glob("*/receipt.json")):
        try:
            if load_record(path, path.stat().st_mtime_ns) is not None:
                result[path.parent.name] = path
        except (OSError, ValueError, AttributeError):
            continue
    return result


def read_record(name):
    files = records()
    if name not in files:
        raise ValueError("unknown experiment")
    filename = files[name]
    value = load_record(filename, filename.stat().st_mtime_ns)
    return {key: value[key] for key in ("profile", "config", "dataset", "summaries", "paired_contrasts",
                                        "training", "runtime_bytes", "native", "precision")}


@lru_cache(maxsize=8)
def task_set(split):
    if split not in ("composition", "in_domain", "long", "shift"):
        raise ValueError("unknown frozen split")
    return load(split, 160)


@lru_cache(maxsize=1)
def compiler_certificate():
    return exhaust()


def integer(cfg, key, default, low, high):
    value = cfg.get(key, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{key} outside {low}–{high}")
    return value


def execute_trial(cfg):
    variant = cfg.get("variant", "A11")
    folder = models().get(cfg.get("model"))
    bits = integer(cfg, "bits", 4, 2, 8)
    if variant not in VARIANTS or bits not in (2, 4, 8):
        raise ValueError("unknown variant or precision")
    disabled = cfg.get("disabled", [])
    if not isinstance(disabled, list) or not set(disabled) <= MODULES:
        raise ValueError("unknown disabled module")
    precision = cfg.get("scale", "row")
    if precision not in ("row", "matrix"):
        raise ValueError("unknown quantisation scale")
    model = None
    if folder is not None:
        audit = verify_package(folder)
        if not audit["ok"]:
            raise ValueError(audit["failure"])
        model = load_decoder(folder / "decoder.axm")
        if bits != 4 or precision != "row":
            model = decode(encode(model, bits, precision))
    elif "decoder" in VARIANTS[variant]:
        raise ValueError("select a trained AXM1 package")
    topology = cfg.get("topology", "modular")
    split = cfg.get("split", "composition")
    task = task_set(split)[integer(cfg, "case", 0, 0, 159)]
    route = Router(model, variant, disabled, topology=topology)
    if cfg.get("calibrate", False):
        for ex in load("support", 32, 11):
            route.observe(ex.sensor[0], ex.symbols[0])
    decision = route.run(task.sensor, task.values, detail=True)
    unmodified = Router(model, variant, topology=topology)
    if cfg.get("calibrate", False):
        for ex in load("support", 32, 11):
            unmodified.observe(ex.sensor[0], ex.symbols[0])
    control = unmodified.run(task.sensor, task.values, detail=True)
    graph = compile_program(decision.operations).describe()
    seed = integer(cfg, "world", 42, 0, 1000000)
    size = integer(cfg, "grid", 7, 5, 16)
    env = episode(route, seed, size, 0.95, True, "memory" not in disabled, True)
    return {"case": {"expected": task.answer, "operations": task.operations, "operands": task.values},
            "decision": asdict(decision), "control": asdict(control), "connectome": route.graph.describe(),
            "circuit": graph,
            "memory": {**route.memory.stats(), "recent_working": list(route.memory.working),
                       "prototype_norms": {k: float((v @ v) ** 0.5)
                                           for k, v in route.memory.semantic.items()}},
            "environment": env,
            "trace_verified": check_trace(decision, route.enabled), "source": "live local execution",
            "precision": {"bits": bits, "scale": precision, "source": "packaged INT4 decoder",
                          "changed": bits != 4 or precision != "row"}}


def import_package(data):
    encoded = data.get("archive", "")
    if not isinstance(encoded, str) or len(encoded) > 48000:
        raise ValueError("archive exceeds upload limit")
    raw = base64.b64decode(encoded, validate=True)
    STATE.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=STATE) as temp:
        temp = Path(temp)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            infos = z.infolist()
            if {f.filename for f in infos} != PACKAGE_FILES or len(infos) != len(PACKAGE_FILES):
                raise ValueError("unexpected archive members")
            if any(f.file_size > 16384 for f in infos):
                raise ValueError("oversize archive member")
            for item in infos:
                (temp / item.filename).write_bytes(z.read(item))
        result = verify_package(temp)
        if not result["ok"]:
            raise ValueError(result["failure"])
        dest = STATE / ("import-" + uuid.uuid4().hex[:12])
        dest.mkdir()
        for name in PACKAGE_FILES:
            (temp / name).replace(dest / name)
    return {"model": dest.relative_to(ROOT).as_posix()}


class Handler(BaseHTTPRequestHandler):
    def _send(self, content, kind="application/json", status=200, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; connect-src 'self'; object-src 'none'")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        try:
            self.end_headers()
            self.wfile.write(content)
        except ConnectionError:
            # Navigation can cancel an in-flight fetch. Do not try to send
            # an HTTP error response after the client has closed the socket.
            self.close_connection = True

    def _json(self, value, status=200):
        self._send(json.dumps(value, allow_nan=False).encode(), status=status)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        try:
            if path in STATIC:
                file, content = STATIC[path]
                self._send((UI / file).read_bytes(), content + "; charset=utf-8")
            elif path == "/favicon.ico":
                self._send(b"", "image/x-icon", 204)
            elif path == "/api/state":
                self._json({"models": list(models()), "records": list(records()),
                            "modules": sorted(MODULES), "variants": sorted(VARIANTS),
                            "variant_modules": {key: sorted(value) for key, value in VARIANTS.items()},
                            "job": EXPERIMENTS.status(),
                            "progress": [x.parent.relative_to(ROOT / "reports").as_posix()
                                         for x in sorted((ROOT / "reports").glob("*/seed-*/progress.json"))]})
            elif path == "/api/record":
                from urllib.parse import parse_qs
                self._json(read_record(parse_qs(query).get("id", [""])[0]))
            elif path == "/api/lab/evidence":
                from axiom.lab import evidence
                self._json(evidence())
            elif path == "/api/studio/evidence":
                from axiom.studio import evidence
                self._json(evidence())
            elif path == "/api/courier/model":
                from urllib.parse import parse_qs
                from axiom.courier_ui import model_asset
                params = parse_qs(query, strict_parsing=True, keep_blank_values=True, max_num_fields=1)
                key = params["alphabet"][0]
                self._send(model_asset(key), "application/octet-stream", filename=f"AXIOM-COURIER-{key}.axw")
            elif path == "/api/courier/axf":
                from urllib.parse import parse_qs
                from axiom.fixed_ui import model_asset
                params = parse_qs(query, strict_parsing=True, keep_blank_values=True, max_num_fields=1)
                key = params["alphabet"][0]
                self._send(model_asset(key), "application/octet-stream", filename=f"AXIOM-FACES-{key}.axf")
            elif path == "/api/studio/model":
                from urllib.parse import parse_qs
                from axiom.studio import model_asset
                params = parse_qs(query, strict_parsing=True, keep_blank_values=True, max_num_fields=1)
                key = params["alphabet"][0]
                self._send(model_asset(key), "application/octet-stream", filename=f"AXIOM-SENSORS-{key}.axj")
            elif path == "/api/lab/package":
                from axiom.lab import package
                self._send(package(), "application/zip", filename="AXIOM-GLYPH.zip")
            elif path == "/api/export":
                from urllib.parse import parse_qs
                folder = models().get(parse_qs(query).get("id", [""])[0])
                if folder is None or not verify_package(folder)["ok"]:
                    raise ValueError("package unavailable or invalid")
                memory = io.BytesIO()
                with zipfile.ZipFile(memory, "w", zipfile.ZIP_DEFLATED) as z:
                    for name in sorted(PACKAGE_FILES):
                        z.write(folder / name, name)
                self._send(memory.getvalue(), "application/zip", filename="sonapse-axiom-package.zip")
            else:
                self._json({"error": "unknown route"}, 404)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self._json({"error": str(error)}, 400)

    def do_POST(self):
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("JSON request required")
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 50000:
                raise ValueError("request size outside limits")
            cfg = json.loads(self.rfile.read(length))
            if not isinstance(cfg, dict):
                raise ValueError("expected JSON object")
            if self.path == "/api/run":
                result = execute_trial(cfg)
            elif self.path in ("/api/lab/trial", "/api/lab/classify"):
                from axiom import lab
                result = lab.trial(cfg) if self.path.endswith("trial") else lab.classify(cfg)
            elif self.path in ("/api/studio/sensor", "/api/studio/lesson"):
                from axiom import studio
                result = studio.sensor(cfg) if self.path.endswith("sensor") else studio.lesson(cfg)
            elif self.path == "/api/courier/trial":
                from axiom.courier_ui import trial
                result = trial(cfg)
            elif self.path == "/api/audit":
                folder = models().get(cfg.get("model"))
                result = {"package": verify_package(folder) if folder else None,
                          "compiler": compiler_certificate()}
            elif self.path == "/api/import":
                result = import_package(cfg)
            elif self.path == "/api/experiments":
                result = EXPERIMENTS.start()
            else:
                return self._json({"error": "unknown route"}, 404)
            self._json(result)
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
            self._json({"error": str(error)}, 400)


def serve(port=8788):
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"SONAPSE-AXIOM at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
