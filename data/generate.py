"""Own generator; outcome and oracle noise are never online features."""
import numpy as np
import pandas as pd

from src.common import ROOT, config, digest, write_json


def generate(cfg=None):
    cfg = cfg or config()
    rng = np.random.default_rng(cfg["seed"])
    orders, events = [], []
    t = cfg["target"]
    for period, (start, end, _) in cfg["periods"].items():
        start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
        n = int((end - start).days * cfg["orders_per_day"])
        times = pd.to_datetime(np.linspace(start.value, end.value, n, endpoint=False).astype("int64"), utc=True)
        distances = rng.uniform(cfg["distance_min"], cfg["distance_max"], n)
        loads = rng.uniform(cfg["load_min"], cfg["load_max"], n)
        rains = rng.random(n) < cfg["rain_probability"]
        noise = rng.normal(0, t["noise_std"], n)
        # Replay: composition drift only; conditional target law stays the same.
        if period == "replay":
            shifted = times >= start + pd.Timedelta(days=7)
            distances[shifted] = rng.uniform(700, 1000, shifted.sum())
        y = np.clip(t["intercept"] + t["distance"] * distances + t["load"] * loads + t["rain"] * rains + noise,
                    t["min"], t["max"])
        for i, pred in enumerate(times):
            oid = f"{period}-{i:06d}"
            event = pred - pd.Timedelta(seconds=10)
            ingested = pred - pd.Timedelta(seconds=1)
            completion = pred + pd.Timedelta(hours=float(y[i]))
            delay = pd.Timedelta(seconds=int(rng.integers(0, 3601)))
            orders.append({"order_id": oid, "user_id": f"{period}-u{i // 3}", "period": period,
                           "event_time": event.isoformat(), "ingested_at": ingested.isoformat(),
                           "prediction_time": pred.isoformat(), "distance_km": distances[i],
                           "rain": "rain" if rains[i] else "dry", "delivered_at": completion.isoformat(),
                           "label_ready_at": (completion + delay).isoformat(), "duration_hours": y[i],
                           "oracle_noise": noise[i]})
            for name, age, arrival, load in [
                ("known", -300, -120, loads[i]),
                ("late", -60, 120, rng.uniform()),
                ("future", 60, 120, rng.uniform())]:
                events.append({"event_id": f"{oid}-{name}", "order_id": oid,
                               "event_time": (pred + pd.Timedelta(seconds=age)).isoformat(),
                               "ingested_at": (pred + pd.Timedelta(seconds=arrival)).isoformat(),
                               "warehouse_load": load})
    orders, events = pd.DataFrame(orders), pd.DataFrame(events)
    out = ROOT / "data/generated"
    out.mkdir(parents=True, exist_ok=True)
    orders.to_csv(out / "orders.csv", index=False, lineterminator="\n")
    events.to_csv(out / "warehouse_events.csv", index=False, lineterminator="\n")
    write_json(out / "checksums.json", {p.name: digest(p) for p in sorted(out.glob("*.csv"))})
    return orders, events


if __name__ == "__main__":
    generate()
