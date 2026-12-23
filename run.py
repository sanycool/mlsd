"""One command from synthetic inputs to offline, HTTP, release and update reports."""
import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"

import time

from data.generate import generate
from src.benchmark import benchmark
from src.common import ROOT, config, write_json
from src.evaluate import evaluate
from src.monitor import monitor
from src.replay import replay
from src.report import make_report
from src.retrain import retrain
from src.train import train


def run():
    start = time.perf_counter()
    cfg = config()
    (ROOT / "reports").mkdir(exist_ok=True)
    print("1/7 generate data", flush=True)
    orders, events = generate(cfg)
    print("2/7 train and select on validation", flush=True)
    models, chosen, bundle, parts, matrices = train(orders, events, cfg)
    print("3/7 evaluate closed test", flush=True)
    evaluate(models, chosen, bundle, parts, matrices, cfg)
    print("4/7 benchmark real HTTP before/after", flush=True)
    result = benchmark(models, bundle, parts, matrices, events, cfg)
    write_json(ROOT / "artifacts/runtime.json", {"mode": result["chosen"]})
    print("5/7 replay shadow, canary, rollback", flush=True)
    replay(parts, events, bundle, cfg)
    print("6/7 monitor mature cohorts", flush=True)
    monitor(parts, matrices, events, bundle, cfg)
    print("7/7 retrain and gate a new candidate", flush=True)
    retrain(parts, matrices, events, bundle, cfg)
    make_report()
    write_json(ROOT / "reports/run.json", {"elapsed_seconds": time.perf_counter() - start, "status": "complete"})
    print(f"Done: {ROOT / 'reports/REPORT.md'}", flush=True)


if __name__ == "__main__":
    run()
