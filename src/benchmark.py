"""Open-loop, real localhost HTTP measurements, identical schedule before/after."""
import concurrent.futures
import json
import os
import pickle
import platform
import threading
import time
import tracemalloc
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

from src.common import ROOT, write_json
from src.features import FEATURES
from src.service import Engine, FeatureStore, fused_predict, make_server


def request_from_order(row):
    return {key: row[key] for key in ["order_id", "user_id", "prediction_time", "distance_km", "rain"]}


def post(url, payload, scheduled=None):
    start = time.perf_counter()
    status, reason = 0, "network_error"
    try:
        raw = json.dumps(payload).encode()
        req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as response:
            value = json.load(response)
            status, reason = response.status, value.get("reason", "ok")
    except urllib.error.HTTPError as exc:
        status, reason = exc.code, "http_error"
    except (OSError, TimeoutError):
        pass
    end = time.perf_counter()
    return {"latency_ms": (end - (scheduled if scheduled is not None else start)) * 1000,
            "http_ms": (end - start) * 1000, "scheduler_lag_ms": (start - scheduled) * 1000 if scheduled else 0,
            "status": status, "reason": reason}


def measure(engine, records, bench, cfg, label):
    server = make_server(engine, max_concurrent=cfg["service"]["max_concurrent"])
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/predict"
    rows = []
    rss_before = psutil.Process().memory_info().rss
    try:
        for i in range(bench["warmup"]):
            post(url, records[i % len(records)])
        for repeat in range(bench["repeats"]):
            start = time.perf_counter()
            futures = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=bench["workers"]) as pool:
                for i in range(bench["requests_per_repeat"]):
                    scheduled = start + i / cfg["service"]["rps"]
                    time.sleep(max(0, scheduled - time.perf_counter()))
                    future = pool.submit(post, url, records[i % len(records)], scheduled)
                    futures.append((i, future))
                for i, future in futures:
                    rows.append({"mode": label, "repeat": repeat, "request": i, **future.result()})
            elapsed = time.perf_counter() - start
            for row in rows[-bench["requests_per_repeat"]:]:
                row["repeat_wall_seconds"] = elapsed
        rss_after = psutil.Process().memory_info().rss
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    latencies = [r["latency_ms"] for r in rows]
    summary = {"mode": label, "n": len(rows), "median_ms": float(np.median(latencies)),
               "p95_ms": float(np.quantile(latencies, .95)), "rss_before_bytes": rss_before,
               "rss_after_bytes": rss_after, "errors": sum(r["status"] != 200 for r in rows),
               "degraded": sum(r["reason"] != "ok" for r in rows),
               "completed_rps": len(rows) / sum(rows[i]["repeat_wall_seconds"] for i in range(0, len(rows), bench["requests_per_repeat"]))}
    return summary, rows


def benchmark(models, bundle, parts, matrices, events, cfg):
    records = [request_from_order(r) for r in parts["test"].to_dict("records")]
    x = matrices["test"]
    pipeline = models["linear"]
    store = FeatureStore(events)
    before = pipeline.predict(x)
    after = np.array([fused_predict(bundle, r) for r in x.to_dict("records")])
    max_diff = float(np.max(np.abs(np.clip(before, 1, 168) - after)))
    if max_diff > 1e-8:
        raise AssertionError("fusion parity failure")
    summaries, raw, model_times = [], [], []
    with threadpool_limits(limits=1):
        for mode in ["pipeline", "fused"]:
            engine = Engine(bundle, store, mode, pipeline, cfg["service"]["feature_timeout_ms"])
            summary, timings = measure(engine, records, cfg["benchmark"], cfg, mode)
            # Separate model-only timer; no storage or JSON. Identical single-row inputs.
            one = x.iloc[:1]
            feature = one.to_dict("records")[0]
            fn = (lambda: pipeline.predict(one)) if mode == "pipeline" else (lambda: fused_predict(bundle, feature))
            for _ in range(20):
                fn()
            tracemalloc.start()
            for i in range(100):
                start = time.perf_counter()
                fn()
                model_times.append({"mode": mode, "iteration": i, "latency_ms": (time.perf_counter() - start) * 1000})
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            local = [r["latency_ms"] for r in model_times if r["mode"] == mode]
            summary.update(model_only_p95_ms=float(np.quantile(local, .95)),
                           model_only_median_ms=float(np.median(local)), model_python_peak_bytes=peak,
                           artifact_bytes=(ROOT / "artifacts/pipeline.joblib").stat().st_size if mode == "pipeline" else (ROOT / "artifacts/bundle-v1.json").stat().st_size,
                           mae_hours=float(np.mean(abs(parts["test"].duration_hours - (before if mode == "pipeline" else after)))))
            summaries.append(summary)
            raw.extend(timings)
    pd.DataFrame(raw).to_csv(ROOT / "reports/http_timings.csv", index=False)
    pd.DataFrame(model_times).to_csv(ROOT / "reports/model_timings.csv", index=False)
    good = summaries[1]["p95_ms"] <= cfg["service"]["p95_budget_ms"] and summaries[1]["errors"] == 0
    chosen = "fused" if good and summaries[1]["p95_ms"] < summaries[0]["p95_ms"] else "pipeline"
    report = {"machine": {"platform": platform.platform(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
                          "ram_bytes": psutil.virtual_memory().total, "python": platform.python_version()},
              "boundary": "scheduled client start through HTTP response body read; includes queueing, feature lookup, transform, model and JSON",
              "threads": 1, "rps": cfg["service"]["rps"], "benchmark": cfg["benchmark"],
              "measurements": summaries, "max_prediction_difference": max_diff, "chosen": chosen,
              "memory_note": "shared process RSS (server+client); tracemalloc is model-only Python peak, not full native peak",
              "scope": "на машине замера; на другой — иначе; localhost HTTP, in-memory feature store"}
    write_json(ROOT / "reports/benchmark.json", report)
    return report
