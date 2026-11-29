"""Frozen GB models, risk-matched calibration and one French external test."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import experiment as base
from transformer_experiment import distribution, forecast, load_model, windows

OUT = Path("results/holdout_fr_2022")
LOCK = OUT / "thresholds.json"
CAL_FILE = Path("work/rte-calibration-2022.csv")
TEST_FILE = Path("work/rte-test-2022.csv")
WEIGHTS = Path("models/gb_transformer.pt")
WEIGHTS_HASH = "e62a6284fea204aafd97461a7ac212e2714b5efeba3f4a3bebf15b4db36c7ffd"
START, SPLIT, END = "2022-01-01", "2022-01-15", "2023-01-01"
RISK = .05


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint():
    names = [WEIGHTS, CAL_FILE, OUT / "protocol.md", Path(__file__),
             Path("transformer_experiment.py"), Path("transformer_model.py"),
             Path("analog_model.py"), Path("experiment.py")]
    return {p.name: digest(p) for p in names}


def hourly(path, start, end):
    rows = pd.read_csv(path, sep=";", usecols=["date_heure", "taux_co2"])
    times = pd.DatetimeIndex(pd.to_datetime(rows.date_heure, utc=True)).tz_convert(None)
    if times.has_duplicates or not ((times >= pd.Timestamp(start)) & (times < pd.Timestamp(end))).all():
        raise ValueError(f"Duplicate timestamps or dates outside expected range in {path}")
    grid = pd.date_range(start, end, freq="30min", inclusive="left")
    values = pd.Series(pd.to_numeric(rows.taux_co2).to_numpy(), index=times).reindex(grid)
    groups = values.resample("h")
    return groups.mean().where(groups.count() == 2)


def predictions(series, start, end):
    if digest(WEIGHTS) != WEIGHTS_HASH:
        raise ValueError("Frozen GB checkpoint has changed")
    net, analogs, strength = load_model(WEIGHTS)
    if strength != .5:
        raise ValueError("Unexpected correction strength")
    subset = base.period(windows(series), start, end, decisions=True)
    if not len(subset[0]):
        raise ValueError("No complete decision windows")
    parts = forecast(net, analogs, subset)
    corrected, _ = distribution(parts, strength)
    return subset[0], base.costs(subset[2]), {"analogs": parts[0], "transformer": corrected}


def calibrate():
    history = hourly(CAL_FILE, "2021-12-01", SPLIT)
    times, costs, models = predictions(history, START, SPLIT)
    thresholds, grid = {}, []
    for name, point in models.items():
        candidates = np.unique(np.r_[0., point.max(axis=1)])
        options = []
        for threshold in candidates:
            stats, _ = base.assess(times, costs, point, threshold)
            eligible = stats["harmful"] <= RISK * stats["n"]
            row = dict(model=name, threshold_g=threshold, eligible=eligible, **stats)
            grid.append(row)
            if eligible:
                options.append(row)
        best = max(options, key=lambda r: (r["saved_g"], -r["harmful"], r["threshold_g"]))
        thresholds[name] = {k: best[k] for k in ("threshold_g", "n", "shifted", "harmful", "saved_pct")}
    record = dict(risk_limit=RISK, files=fingerprint(), thresholds=thresholds)
    if LOCK.exists() and json.loads(LOCK.read_text()) != record:
        raise ValueError("New calibration differs from the recorded thresholds")
    pd.DataFrame(grid).to_csv(OUT / "calibration_grid.csv", index=False)
    LOCK.write_text(json.dumps(record, indent=2), encoding="utf8")
    print(json.dumps(thresholds, indent=2))


def paired(traces):
    daily = traces.groupby([traces.time.dt.normalize(), "model"])[["saved_g", "now_g"]].sum().unstack()
    days = pd.date_range(SPLIT, END, freq="D", inclusive="left")
    daily = daily.reindex(days, fill_value=0.)
    delta = (daily.saved_g.transformer - daily.saved_g.analogs).to_numpy()
    denominator = daily.now_g.analogs.to_numpy()
    n = len(days)
    starts = np.random.default_rng(42).integers(n, size=(3000, (n + 6) // 7))
    selected = ((starts[:, :, None] + np.arange(7)) % n).reshape(3000, -1)[:, :n]
    samples = 100 * delta[selected].sum(axis=1) / denominator[selected].sum(axis=1)
    low, high = np.quantile(samples, [.025, .975])
    return dict(diff_pp=100 * delta.sum() / denominator.sum(), lower95_pp=low, upper95_pp=high)


def evaluate():
    lock = json.loads(LOCK.read_text())
    if lock["files"] != fingerprint() or lock["risk_limit"] != RISK:
        raise ValueError("Frozen settings or inputs have changed")
    history = hourly(CAL_FILE, "2021-12-01", SPLIT)
    external = hourly(TEST_FILE, SPLIT, END)
    times, costs, models = predictions(pd.concat([history, external]), SPLIT, END)
    rows, traces = [], []
    for name, point in models.items():
        threshold = lock["thresholds"][name]["threshold_g"]
        stats, trace = base.assess(times, costs, point, threshold)
        rows.append(dict(model=name, threshold_g=threshold, **stats))
        traces.append(trace.assign(model=name))
    decisions = pd.concat(traces, ignore_index=True)
    result = dict(test_sha256=digest(TEST_FILE), complete_test_hours=int(external.notna().sum()),
                  test_hours=len(external), n=len(times), **paired(decisions))
    pd.DataFrame(rows).to_csv(OUT / "test.csv", index=False)
    decisions.to_csv(OUT / "decisions.csv", index=False)
    (OUT / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(pd.DataFrame(rows).to_string(index=False))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["calibrate", "test"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.stage == "calibrate":
        calibrate()
    else:
        evaluate()
