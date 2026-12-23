"""HTTP JSON interface; shared feature assembly, bounded dependency wait and admission."""
import argparse
import asyncio
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import joblib
import numpy as np
import pandas as pd

from src.common import ROOT, config, digest
from src.features import FEATURES, SCHEMA_VERSION, assemble, event_index, timestamp


class InputError(ValueError):
    pass


def validate_request(value):
    if not isinstance(value, dict):
        raise InputError("JSON object required")
    for key in ["order_id", "user_id", "prediction_time", "distance_km", "rain"]:
        if key not in value:
            raise InputError(f"missing:{key}")
    for key in ["order_id", "user_id", "rain"]:
        if not isinstance(value[key], str) or not value[key] or len(value[key]) > 128:
            raise InputError(f"invalid:{key}")
    distance = value["distance_km"]
    if isinstance(distance, bool) or not isinstance(distance, (int, float)) or not math.isfinite(distance) or not 0 <= distance <= 1000:
        raise InputError("invalid:distance_km")
    try:
        timestamp(value["prediction_time"])
    except (ValueError, TypeError, OverflowError) as exc:
        raise InputError("invalid:prediction_time") from exc
    return value


def check_bundle(bundle):
    if bundle["schema_version"] != SCHEMA_VERSION or bundle["features"] != FEATURES:
        raise ValueError("incompatible feature schema/order")
    values = [bundle["intercept"], bundle["radius"], bundle["fallback_hours"],
              *bundle["numeric_coef"], *bundle["numeric_impute"], *bundle["rain_coef"].values()]
    if not all(math.isfinite(x) for x in values) or len(bundle["numeric_coef"]) != 2 or len(bundle["numeric_impute"]) != 2:
        raise ValueError("invalid bundle numbers")
    if bundle["radius"] <= 0 or not 1 <= bundle["fallback_hours"] <= 168 or not bundle["version"]:
        raise ValueError("invalid bundle metadata")
    return bundle


def load_bundle(path=None):
    path = path or ROOT / "artifacts/bundle-v1.json"
    manifest_path = path.parent / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest["files"].get(path.name)
        if expected is None or digest(path) != expected:
            raise ValueError("artifact checksum mismatch or unregistered artifact")
    return check_bundle(json.loads(path.read_text(encoding="utf-8")))


def fused_predict(bundle, features):
    values = [features["distance_km"], features["warehouse_load"]]
    values = [bundle["numeric_impute"][i] if value is None else value for i, value in enumerate(values)]
    p = bundle["intercept"] + sum(c * x for c, x in zip(bundle["numeric_coef"], values))
    p += bundle["rain_coef"].get(features["rain"], 0)
    return min(168., max(1., p))


class FeatureStore:
    def __init__(self, events, delay_seconds=0):
        self.events = event_index(events)
        self.delay_seconds = delay_seconds

    async def get(self, order_id):
        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        return self.events.get(order_id, [])


class Engine:
    def __init__(self, bundle, store, mode="fused", pipeline=None, timeout_ms=20):
        self.bundle = check_bundle(bundle)
        self.store, self.mode, self.pipeline, self.timeout_ms = store, mode, pipeline, timeout_ms

    async def infer(self, request):
        request = validate_request(request)
        reason = None
        try:
            events = await asyncio.wait_for(self.store.get(request["order_id"]), self.timeout_ms / 1000)
            features = assemble(request, events)
            if features["warehouse_load"] is None:
                reason = "feature_missing"
        except asyncio.TimeoutError:
            reason = "feature_timeout"
        except (ConnectionError, OSError):
            reason = "feature_unavailable"
        except ValueError:
            reason = "feature_contract"
        if reason:
            # A degraded estimate is explicitly flagged and must not be a firm customer promise.
            return {"order_id": request["order_id"], "version": self.bundle["version"],
                    "schema_version": self.bundle["schema_version"], "source": "fallback", "reason": reason,
                    "eta_hours": self.bundle["fallback_hours"], "lower_90": 1., "upper_90": 168.,
                    "firm_promise": False}
        if self.mode == "pipeline":
            p = float(np.clip(self.pipeline.predict(pd.DataFrame([features], columns=FEATURES))[0], 1, 168))
        else:
            p = fused_predict(self.bundle, features)
        return {"order_id": request["order_id"], "version": self.bundle["version"],
                "schema_version": self.bundle["schema_version"], "source": self.mode,
                "reason": "unknown_rain" if request["rain"] not in self.bundle["rain_coef"] else "ok",
                "eta_hours": p, "lower_90": max(1., p - self.bundle["radius"]),
                "upper_90": min(168., p + self.bundle["radius"]), "firm_promise": True}


def make_server(engine, host="127.0.0.1", port=0, max_concurrent=16):
    admission = threading.BoundedSemaphore(max_concurrent)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, status, value):
            data = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.respond(200, {"status": "ready", "version": engine.bundle["version"]})
            else:
                self.respond(404, {"error": "not_found"})

        def do_POST(self):
            if self.path != "/predict":
                self.respond(404, {"error": "not_found"})
                return
            if not admission.acquire(blocking=False):
                self.respond(503, {"error": "capacity_exhausted", "retry_after_seconds": 1})
                return
            try:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 16384:
                        raise InputError("invalid content length")
                    self.connection.settimeout(2)
                    request = json.loads(self.rfile.read(length))
                    response = asyncio.run(engine.infer(request))
                except (InputError, json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                    self.respond(422, {"error": str(exc)})
                    return
                self.respond(200, response)
            finally:
                admission.release()

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = max_concurrent

    return Server((host, port), Handler)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--mode", choices=["pipeline", "fused"], default=None)
    args = parser.parse_args()
    cfg = config()
    active = json.loads((ROOT / "artifacts/active.json").read_text())
    bundle = load_bundle(ROOT / "artifacts" / active["bundle"])
    mode = args.mode or json.loads((ROOT / "artifacts/runtime.json").read_text())["mode"]
    events = pd.read_csv(ROOT / "data/generated/warehouse_events.csv")
    pipeline_path = "retrained.joblib" if bundle["version"] == "delivery-v3-retrained" else "pipeline.joblib"
    pipeline = None
    if mode == "pipeline":
        payload = joblib.load(ROOT / "artifacts" / pipeline_path)
        if payload["version"] != bundle["version"]:
            raise ValueError("pipeline and bundle versions differ")
        pipeline = payload["pipeline"]
    # A retrained fused bundle cannot be paired with the original sklearn pipeline.
    if mode == "pipeline" and bundle["version"] not in ("delivery-v1", "delivery-v3-retrained"):
        raise ValueError("no pipeline for selected bundle version")
    engine = Engine(bundle, FeatureStore(events), mode, pipeline, cfg["service"]["feature_timeout_ms"])
    server = make_server(engine, port=args.port, max_concurrent=cfg["service"]["max_concurrent"])
    print(f"HTTP service: http://127.0.0.1:{args.port}; model={bundle['version']}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    run()
