"""Executed shadow, sticky canary, technical incident, rollback and recovery."""
import asyncio
import hashlib
import json
import time

import numpy as np
import pandas as pd

from src.benchmark import request_from_order
from src.common import ROOT, write_json
from src.service import Engine, FeatureStore, InputError, check_bundle


def route(user_id, share):
    bucket = int.from_bytes(hashlib.sha256(user_id.encode()).digest()[:8], "big") / 2**64
    return bucket < share


class RollbackGuard:
    def __init__(self, min_requests=1000, error_limit=.01, latency_limit=100, bad_windows=2):
        self.minimum, self.error_limit, self.latency_limit, self.limit = min_requests, error_limit, latency_limit, bad_windows
        self.streak = 0

    def observe(self, n, errors, p95):
        if n < self.minimum:
            self.streak = 0
            return "insufficient_data"
        bad = errors / n > self.error_limit or p95 > self.latency_limit
        self.streak = self.streak + 1 if bad else 0
        return "rollback" if self.streak >= self.limit else ("unhealthy" if bad else "healthy")


def restore(stable, candidate):
    check_bundle(stable)
    check_bundle(candidate)
    if stable["schema_version"] != candidate["schema_version"] or stable["features"] != candidate["features"]:
        raise ValueError("cannot restore an incompatible bundle")
    # One pointer names the entire immutable data/transform/model bundle.
    write_json(ROOT / "artifacts/active.json", {"bundle": "bundle-v1.json"})
    return dict(stable)


async def _replay(parts, events, bundle, cfg, inject, candidate=None, candidate_file="bundle-v2.json"):
    candidate = candidate or json.loads((ROOT / "artifacts/bundle-v2.json").read_text())
    store = FeatureStore(events)
    engines = {"stable": Engine(bundle, store), "candidate": Engine(candidate, store)}
    records = [request_from_order(r) for r in parts["replay"].to_dict("records")]
    journal, raw = [], []
    shadow_diffs = []
    for request in records[:240]:
        a = await engines["stable"].infer(request)
        b = await engines["candidate"].infer(request)
        shadow_diffs.append(abs(a["eta_hours"] - b["eta_hours"]))
    journal.append({"event": "shadow", "n": len(shadow_diffs), "max_difference_hours": max(shadow_diffs), "affects_decisions": False})
    guard = RollbackGuard(cfg["release"]["min_requests"], cfg["release"]["error_rate_limit"],
                          cfg["service"]["p95_budget_ms"], cfg["release"]["bad_windows"])
    request_i, window = 0, 0
    for share in cfg["release"]["shares"]:
        good_windows = 0
        pending = []
        while good_windows < 2 and window < 40:
            window += 1
            for i in range(cfg["release"]["window_requests"]):
                request = dict(records[request_i % len(records)])
                is_candidate = route(request["user_id"], share)
                assigned = "candidate" if is_candidate else "stable"
                # Break only the candidate adapter, so stable remains recoverable.
                broken = inject and share >= .5 and is_candidate and i % 20 == 0
                if broken:
                    request.pop("distance_km")
                start = time.perf_counter()
                try:
                    response = await engines[assigned].infer(request)
                    json.dumps(response)
                    error = int(response["source"] == "fallback")
                    reason = response["reason"]
                except InputError as exc:
                    error, reason = 1, str(exc)
                elapsed = (time.perf_counter() - start) * 1000
                row = {"request_id": f"{int(inject)}-{request_i}", "window": window,
                       "virtual_seconds": request_i / cfg["service"]["rps"], "user_id": request["user_id"],
                       "version": engines[assigned].bundle["version"], "assigned": assigned,
                       "error": error, "reason": reason, "latency_ms": elapsed, "contract_fault": broken}
                raw.append(row)
                if is_candidate:
                    pending.append(row)
                request_i += 1
            if len(pending) < guard.minimum:
                journal.append({"event": "accumulate", "window": window, "share": share,
                                "candidate_n": len(pending), "status": "insufficient_data"})
                continue
            n, errors = len(pending), sum(r["error"] for r in pending)
            p95 = float(np.quantile([r["latency_ms"] for r in pending], .95))
            verdict = guard.observe(n, errors, p95)
            journal.append({"event": "canary_window", "window": window, "share": share,
                            "candidate_n": n, "errors": errors, "error_rate": errors / n,
                            "p95_ms": p95, "status": verdict, "virtual_end_seconds": request_i / 20})
            pending = []
            if verdict == "rollback":
                restored = restore(bundle, candidate)
                recovery = Engine(restored, store)
                differences = []
                for request in records[:200]:
                    response = await recovery.infer(request)
                    reference = await engines["stable"].infer(request)
                    differences.append(abs(response["eta_hours"] - reference["eta_hours"]))
                    if response["version"] != bundle["version"] or response["schema_version"] != bundle["schema_version"]:
                        raise AssertionError("rollback incompatible")
                journal.append({"event": "rollback_and_recovery", "active_version": restored["version"],
                                "recovery_requests": len(differences), "max_difference": max(differences),
                                "bundle_restored": ["data_version", "schema_version", "numeric_coef", "numeric_impute", "rain_coef", "radius"]})
                return journal, raw
            good_windows = good_windows + 1 if verdict == "healthy" else 0
        if good_windows < 2:
            journal.append({"event": "blocked", "reason": "insufficient evidence"})
            return journal, raw
        journal.append({"event": "stage_passed", "share": share})
    write_json(ROOT / "artifacts/active.json", {"bundle": candidate_file})
    # Execute full-traffic probes after the pointer switches, not just a plan entry.
    full_traffic = Engine(candidate, store)
    for request in records[:200]:
        response = await full_traffic.infer(request)
        if response["version"] != candidate["version"] or response["source"] == "fallback":
            raise AssertionError("promotion probe failed")
    journal.append({"event": "promoted", "active_version": candidate["version"], "share": 1, "full_traffic_probes": 200})
    return journal, raw


def replay(parts, events, bundle, cfg):
    clean_journal, clean_raw = asyncio.run(_replay(parts, events, bundle, cfg, False))
    restore(bundle, dict(bundle, version="delivery-v2"))
    incident_journal, incident_raw = asyncio.run(_replay(parts, events, bundle, cfg, True))
    write_json(ROOT / "reports/release_clean.json", clean_journal)
    write_json(ROOT / "reports/release_incident.json", incident_journal)
    pd.DataFrame(clean_raw + incident_raw).to_csv(ROOT / "reports/release_requests.csv", index=False)
    recovery = next((r for r in incident_journal if r["event"] == "rollback_and_recovery"), None)
    faults = [r for r in incident_raw if r["contract_fault"]]
    first_fault = faults[0] if faults else None
    windows = [r for r in incident_journal if r["event"] == "canary_window" and r["errors"] > 0]
    incident = {"injected": "candidate adapter removes required distance_km on 5% of its requests",
                "first_error": first_fault, "bad_evidence_windows": windows, "recovery": recovery,
                "clean_promotion_executed": any(r["event"] == "promoted" for r in clean_journal),
                "observations_to_first_signal": 1 if first_fault else None,
                "note": "virtual 20rps; requests replayed as load-amplified retries, no wall-clock throughput claim"}
    write_json(ROOT / "reports/incident.json", incident)
    if recovery is None or recovery["max_difference"] != 0:
        raise AssertionError("automatic rollback/recovery did not execute")
    return incident
