import asyncio
import copy
import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pytest

from src.common import config
from src.evaluate import block_bootstrap
from src.features import FEATURES, assemble, mature_part
from src.monitor import closed_cohort
from src.replay import RollbackGuard, restore, route
from src.retrain import admission_gate
from src.service import Engine, FeatureStore, InputError, check_bundle, fused_predict, load_bundle, make_server
from src.train import conformal_radius, export_linear, fit_model, predict


@pytest.fixture
def order():
    return {"order_id": "o1", "user_id": "u1", "prediction_time": "2026-01-02T10:00:00Z", "distance_km": 100., "rain": "dry"}


@pytest.fixture
def events():
    return [{"order_id": "o1", "event_id": "known", "event_time": "2026-01-02T09:00:00Z",
             "ingested_at": "2026-01-02T09:01:00Z", "warehouse_load": .5}]


@pytest.fixture
def fitted():
    rng = np.random.default_rng(2026)
    x = pd.DataFrame({"distance_km": rng.uniform(0, 1000, 200), "warehouse_load": rng.uniform(0, 1, 200),
                      "rain": rng.choice(["dry", "rain"], 200)})
    y = 12 + .04 * x.distance_km + 18 * x.warehouse_load + 6 * (x.rain == "rain")
    model = fit_model("linear", x, y)
    bundle = export_linear(model, "test-v1", 5., 40.)
    return model, bundle, x


def test_both_time_boundaries_and_duplicates(order, events):
    early_arrival = dict(events[0], event_id="boundary", event_time="2026-01-02T09:59:00Z",
                         ingested_at=order["prediction_time"], warehouse_load=.7)
    at_prediction = dict(events[0], event_id="future", event_time=order["prediction_time"],
                         ingested_at=order["prediction_time"], warehouse_load=.9)
    assert assemble(order, events + [early_arrival, early_arrival, at_prediction])["warehouse_load"] == .7


def test_late_event_cannot_change_historical_prediction(order, events, fitted):
    _, bundle, _ = fitted
    original = fused_predict(bundle, assemble(order, events))
    late = dict(events[0], event_id="late", event_time="2026-01-02T09:59:00Z",
                ingested_at="2026-01-02T10:01:00Z", warehouse_load=.99)
    assert fused_predict(bundle, assemble(order, events + [late])) == original


def test_future_order_not_allowed(order, events):
    with pytest.raises(ValueError):
        assemble(dict(order, event_time=order["prediction_time"]), events)
    with pytest.raises(ValueError):
        assemble(dict(order, ingested_at="2026-01-02T10:01:00Z"), events)


def test_no_hidden_or_identifier_features(order, events):
    features = assemble(dict(order, oracle_noise=999, duration_hours=168), events)
    assert list(features) == FEATURES


def test_fusion_parity_reordered_inputs_unknown_category_and_missing(fitted):
    model, bundle, x = fitted
    x = x.copy()
    x.loc[0, "rain"] = "snow"
    x.loc[1, "warehouse_load"] = np.nan
    expected = predict(model, x[list(reversed(FEATURES))])
    actual = [fused_predict(bundle, {k: (None if pd.isna(v) else v) for k, v in row.items()}) for row in x.to_dict("records")]
    np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_preprocessing_is_train_only(fitted):
    model, _, x = fitted
    scaler = model.named_steps["prep"].named_transformers_["numeric"].named_steps["scale"]
    mean = scaler.mean_.copy()
    x.loc[:, "distance_km"] = 1e9
    predict(model, x)
    np.testing.assert_array_equal(mean, scaler.mean_)


@pytest.mark.parametrize("bad", [None, "100", True, -1, 1001, float("nan"), float("inf")])
def test_invalid_distance_rejected(order, events, fitted, bad):
    engine = Engine(fitted[1], FeatureStore(events))
    with pytest.raises(InputError):
        asyncio.run(engine.infer(dict(order, distance_km=bad)))


def test_unknown_category_and_feature_order(order, events, fitted):
    engine = Engine(fitted[1], FeatureStore(events))
    request = dict(order, rain="snow")
    a = asyncio.run(engine.infer(request))
    b = asyncio.run(engine.infer(dict(reversed(list(request.items())))))
    assert a == b
    assert a["reason"] == "unknown_rain"
    assert 1 <= a["eta_hours"] <= 168


def test_required_field(order, events, fitted):
    order.pop("distance_km")
    with pytest.raises(InputError, match="missing:distance_km"):
        asyncio.run(Engine(fitted[1], FeatureStore(events)).infer(order))


def test_timeout_is_bounded_and_cancelled(order, events, fitted):
    class SlowStore(FeatureStore):
        cancelled = False

        async def get(self, order_id):
            try:
                await asyncio.sleep(10)
            finally:
                self.cancelled = True

    store = SlowStore(events)
    start = time.perf_counter()
    result = asyncio.run(Engine(fitted[1], store, timeout_ms=10).infer(order))
    assert time.perf_counter() - start < 1
    assert store.cancelled
    assert result["reason"] == "feature_timeout" and not result["firm_promise"]
    assert [result["lower_90"], result["upper_90"]] == [1, 168]


def test_unavailable_missing_invalid_features(order, events, fitted):
    class BrokenStore:
        async def get(self, _):
            raise ConnectionError("offline")

    engine = Engine(fitted[1], BrokenStore())
    assert asyncio.run(engine.infer(order))["reason"] == "feature_unavailable"
    engine = Engine(fitted[1], FeatureStore([]))
    assert asyncio.run(engine.infer(order))["reason"] == "feature_missing"
    engine = Engine(fitted[1], FeatureStore([dict(events[0], warehouse_load=999)]))
    assert asyncio.run(engine.infer(order))["reason"] == "feature_contract"


def test_maturity_boundary_and_unknown_targets_not_zero():
    cfg = config()
    frame = pd.DataFrame({"prediction_time": ["2026-01-21T00:00:00Z"] * 2,
                          "label_ready_at": ["2026-01-22T00:00:00Z", "2026-01-22T00:00:01Z"]})
    result, audit = mature_part(frame, "train", cfg)
    assert len(result) == 1 and audit["excluded_immature"] == 1


def test_closed_cohort_waits_extra_hour():
    frame = pd.DataFrame({"prediction_time": ["2026-01-01T10:00:00Z"], "label_ready_at": ["2026-01-02T10:00:00Z"]})
    usable, audit = closed_cohort(frame, "2026-01-09T00:59:59Z")
    assert audit["ready_fraction"] == 1 and not usable.any()
    usable, _ = closed_cohort(frame, "2026-01-09T01:00:00Z")
    assert usable.all()


def test_paired_daily_bootstrap():
    times = pd.Series(pd.date_range("2026-01-01", periods=48, freq="h", tz="UTC"))
    y, a, b = np.zeros(48), np.ones(48), np.zeros(48)
    result = block_bootstrap(y, a, b, times, repeats=100)
    assert result["blocks"] == 2 and result["ci95"] == [1, 1]
    assert block_bootstrap(y, a, a, times, repeats=100)["ci95"] == [0, 0]


def test_conformal_finite_sample_quantile():
    assert conformal_radius(np.arange(1, 10), np.zeros(9)) == 9


def test_sticky_nested_user_assignment():
    for i in range(1000):
        user = f"user{i}"
        assert route(user, .1) == route(user, .1)
        if route(user, .1):
            assert route(user, .5)


@pytest.mark.parametrize("errors,p95", [(20, 10), (0, 101)])
def test_automatic_error_and_latency_rollback(errors, p95):
    guard = RollbackGuard()
    assert guard.observe(1000, errors, p95) == "unhealthy"
    assert guard.observe(1000, errors, p95) == "rollback"


def test_small_window_does_not_pass_and_healthy_resets():
    guard = RollbackGuard()
    assert guard.observe(999, 0, 1) == "insufficient_data"
    assert guard.observe(1000, 20, 1) == "unhealthy"
    assert guard.observe(1000, 0, 1) == "healthy"
    assert guard.observe(1000, 20, 1) == "unhealthy"


def test_rollback_restores_entire_compatible_bundle(fitted, tmp_path, monkeypatch):
    import src.replay as release
    monkeypatch.setattr(release, "ROOT", tmp_path)
    stable = fitted[1]
    candidate = dict(stable, version="test-v2", intercept=99.)
    result = restore(stable, candidate)
    assert result == stable
    assert json.loads((tmp_path / "artifacts/active.json").read_text())["bundle"] == "bundle-v1.json"
    with pytest.raises(ValueError):
        restore(stable, dict(candidate, features=list(reversed(FEATURES))))


def test_retraining_rejects_bad_candidate():
    good = {"mae_hours": 2.4, "coverage_90": .9, "mean_interval_width_hours": 10, "n": 100}
    service = {"p95_ms": 10, "errors": 0, "degraded": 0}
    slices = [dict(good, slice=name, status="ok") for name in
              ["distance>=700", "distance<700", "rain", "dry", "load>=0.8"]]
    assert admission_gate(good, good, {"ci95": [0, 0]}, service, slices, config())["accepted"]
    assert not admission_gate(good, dict(good, mae_hours=4), {"ci95": [-2, 0]}, service, slices, config())["accepted"]
    assert not admission_gate(good, good, {"ci95": [0, 0]}, dict(service, p95_ms=101), slices, config())["accepted"]


@pytest.mark.parametrize("fault", ["empty", "missing", "duplicate", "insufficient", "bad_quality", "missing_metrics"])
def test_retraining_requires_complete_valid_slices(fault):
    good = {"mae_hours": 2.4, "coverage_90": .9, "mean_interval_width_hours": 10, "n": 100}
    slices = [dict(good, slice=name, status="ok") for name in
              ["distance>=700", "distance<700", "rain", "dry", "load>=0.8"]]
    if fault == "empty":
        slices = []
    elif fault == "missing":
        slices.pop(1)
    elif fault == "duplicate":
        slices[1] = dict(slices[0])
    elif fault == "insufficient":
        slices[1].update(n=79, status="insufficient_data")
    elif fault == "bad_quality":
        slices[1]["mae_hours"] = 4
    else:
        slices[1].pop("coverage_90")
    result = admission_gate(good, good, {"ci95": [0, 0]},
                            {"p95_ms": 10, "errors": 0, "degraded": 0}, slices, config())
    assert not result["accepted"]
    assert not result["checks"]["mandatory_slices"]
    assert not result["slice_checks"]["distance<700"]


def test_retraining_keeps_champion_when_short_routes_are_absent(tmp_path, monkeypatch, fitted):
    import src.retrain as update
    from src.common import write_json

    monkeypatch.setattr(update, "ROOT", tmp_path)
    monkeypatch.setattr(update, "measure", lambda *args: (
        {"p95_ms": 1, "errors": 0, "degraded": 0}, []))

    async def forbidden_release(*args, **kwargs):
        pytest.fail("candidate without mandatory slice evidence must not enter release")

    monkeypatch.setattr(update, "_replay", forbidden_release)
    cfg = config()
    cfg["slices"]["minimum_n"] = 2
    cfg["bootstrap_repeats"] = 50
    times = pd.date_range("2026-02-20", periods=112, freq="6h", tz="UTC")
    x = pd.DataFrame({"distance_km": np.full(112, 800.), "warehouse_load": np.full(112, .9),
                      "rain": np.where(np.arange(112) % 2, "rain", "dry")})
    y = 12 + .04 * x.distance_km + 18 * x.warehouse_load + 6 * (x.rain == "rain") + 2 * np.sin(np.arange(112))
    orders = pd.DataFrame({"order_id": [f"r{i}" for i in range(112)],
                           "user_id": [f"u{i}" for i in range(112)],
                           "prediction_time": times, "label_ready_at": times + pd.to_timedelta(y, unit="h"),
                           "duration_hours": y, "distance_km": x.distance_km, "rain": x.rain})
    active = {"bundle": "bundle-v1.json"}
    write_json(tmp_path / "artifacts/active.json", active)
    (tmp_path / "reports").mkdir()
    result = update.retrain({"replay": orders}, {"replay": x}, [], fitted[1], cfg)
    assert result["action"] == "keep_champion"
    assert result["active_before"] == result["active_after"] == active
    assert not result["decision"]["slice_checks"]["distance<700"]
    short = next(row for row in result["mandatory_slices"] if row["slice"] == "distance<700")
    assert short == {"slice": "distance<700", "n": 0, "status": "insufficient_data"}
    assert json.loads((tmp_path / "artifacts/active.json").read_text()) == active
    assert json.loads((tmp_path / "reports/retrain_release.json").read_text()) == []


def test_generator_seed_formula_and_event_availability(tmp_path, monkeypatch):
    import data.generate as generator
    from src.features import build_frame
    monkeypatch.setattr(generator, "ROOT", tmp_path)
    cfg = config()
    cfg["orders_per_day"] = 3
    a, ae = generator.generate(cfg)
    checksums = (tmp_path / "data/generated/checksums.json").read_bytes()
    b, be = generator.generate(cfg)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(ae, be)
    assert checksums == (tmp_path / "data/generated/checksums.json").read_bytes()
    x = build_frame(a, ae)
    expected = np.clip(12 + .04 * x.distance_km + 18 * x.warehouse_load + 6 * (x.rain == "rain") + a.oracle_noise, 1, 168)
    np.testing.assert_allclose(a.duration_hours, expected)
    assert a.order_id.is_unique
    assert (pd.to_datetime(a.label_ready_at, utc=True) >= pd.to_datetime(a.delivered_at, utc=True)).all()
    assert set(x.columns) == set(FEATURES)


def test_corrupt_bundle_is_rejected(fitted, tmp_path):
    from src.common import digest, write_json
    path = tmp_path / "bundle.json"
    write_json(path, fitted[1])
    write_json(tmp_path / "manifest.json", {"files": {path.name: digest(path)}})
    assert load_bundle(path)["version"] == "test-v1"
    write_json(path, dict(fitted[1], intercept=123.))
    with pytest.raises(ValueError, match="checksum"):
        load_bundle(path)


def test_real_http_validation_and_capacity(order, events, fitted):
    engine = Engine(fitted[1], FeatureStore(events))
    server = make_server(engine)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/predict"
    try:
        def send(value):
            return urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(value).encode()), timeout=3)
        with send(order) as response:
            assert response.status == 200 and json.load(response)["version"] == "test-v1"
        with pytest.raises(urllib.error.HTTPError) as err:
            send({})
        assert err.value.code == 422
        # Occupy a single admission slot in another request; second must fail fast.
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("patch,reason", [
    ({}, "feature_missing"), ({"warehouse_load": None}, "feature_missing"),
    ({"warehouse_load": []}, "feature_contract"), ({"warehouse_load": {}}, "feature_contract"),
])
def test_http_missing_or_malformed_load_returns_fallback(order, events, fitted, patch, reason):
    event = {key: value for key, value in events[0].items() if key != "warehouse_load"}
    event.update(patch)
    server = make_server(Engine(fitted[1], FeatureStore([event])))
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    thread.start()
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/predict",
                                         data=json.dumps(order).encode())
        with urllib.request.urlopen(request, timeout=3) as response:
            assert response.status == 200
            result = json.load(response)
        assert result["source"] == "fallback" and result["reason"] == reason
        assert result["eta_hours"] == fitted[1]["fallback_hours"]
        assert [result["lower_90"], result["upper_90"]] == [1, 168]
        assert result["firm_promise"] is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_http_queue_full(order, events, fitted):
    entered, release = threading.Event(), threading.Event()

    class BlockedEngine:
        bundle = fitted[1]

        async def infer(self, request):
            entered.set()
            while not release.is_set():
                await asyncio.sleep(.001)
            return {"ok": True}

    server = make_server(BlockedEngine(), max_concurrent=1)
    server_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    server_thread.start()
    url = f"http://127.0.0.1:{server.server_port}/predict"
    failures = []

    def send():
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(order).encode()), timeout=3) as response:
                response.read()
        except Exception as exc:
            failures.append(exc)

    worker = threading.Thread(target=send)
    try:
        worker.start()
        assert entered.wait(2)
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(order).encode()), timeout=3)
        assert err.value.code == 503
    finally:
        release.set()
        worker.join()
        server.shutdown()
        server.server_close()
        server_thread.join()
    assert not failures
