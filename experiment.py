"""Chronological GB/FR experiment. Run from this project's root."""
from pathlib import Path
import hashlib
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


DATA = Path("work/lets-wait-awhile/data")
OUT = Path("results")
MODELS = Path("models")
HASHES = {
    "gb": "5c771b6d31c6082343e0d9e3a3fc03d05defb6f4cdcc525a374a26ec337a86ac",
    "fr": "c097e7f5c64afdfb6e168fc4ba5a920b90f84614fe7eb4e60f2daf65cdde0142",
}
KINDS = ("intensity", "direct", "adjacent")
START, CAL, TEST, END = "2020-01-01", "2020-09-01", "2020-09-15", "2021-01-01"
HOUR = pd.Timedelta(hours=1)


def read_hourly(region):
    path = DATA / f"{region}_ci.csv"
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != HASHES[region]:
        raise ValueError(f"Unexpected source revision for {path}")
    frame = pd.read_csv(path, parse_dates=["Time"]).set_index("Time")
    s = frame["Carbon Intensity"]
    assert s.index.is_unique and s.index.is_monotonic_increasing and np.isfinite(s).all()
    if region == "fr":
        hourly = s[s.index.minute == 0]
    else:
        minutes = s.index.to_series().diff().dropna() / pd.Timedelta(minutes=1)
        assert set(minutes.unique()) <= {15, 30}
        # Integrate a piecewise constant signal on a uniform quarter-hour grid.
        quarters = s.asfreq("15min").ffill(limit=1).resample("h")
        hourly = quarters.mean().where(quarters.count() == 4)
    return hourly.asfreq("h")


def make_windows(series):
    # At t the interval [t-2h,t-1h) is the last available observation.
    history = np.column_stack([series.shift(lag) for lag in range(25, 1, -1)])
    clock = series.index.hour.to_numpy() * 2 * np.pi / 24
    x = np.column_stack((history, np.sin(clock), np.cos(clock)))
    future = np.column_stack([series.shift(-i) for i in range(8)])
    valid = np.isfinite(x).all(axis=1) & np.isfinite(future).all(axis=1)
    return series.index[valid], x[valid], future[valid]


def period(data, start, end, decisions=False):
    times, x, y = data
    mask = (times >= pd.Timestamp(start)) & (times + 8 * HOUR <= pd.Timestamp(end))
    if decisions:
        mask &= times.hour.isin([0, 6, 12, 18])
    return times[mask], x[mask], y[mask]


def costs(intensity):
    # Two hours at 0.5 kW: costs in gCO2e per 1 kWh task.
    return (intensity[:, 1:] + intensity[:, :-1]) * 0.5


def training_before(data, cutoff):
    # All training labels must have become available before the first decision.
    return period(data, START, pd.Timestamp(cutoff) - HOUR)


def saving(cost):
    return cost[:, [0]] - cost


def train(kind, x, future, seed=42):
    actual = costs(future)
    targets = {"intensity": future, "direct": saving(actual)[:, 1:],
               "adjacent": actual[:, :-1] - actual[:, 1:]}[kind]
    net = MLPRegressor(hidden_layer_sizes=(32,), activation="relu", solver="adam",
                       learning_rate_init=0.001, batch_size=128, max_iter=100,
                       n_iter_no_change=101, random_state=seed)
    model = TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), net),
                                       transformer=StandardScaler())
    # Fixed epoch budget for every fit; no random temporal validation split.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(x, targets)
    return model


def predict(kind, model, x):
    values = model.predict(x)
    if kind == "intensity":
        return saving(costs(values))
    if kind == "adjacent":
        values = values.cumsum(axis=1)
    return np.column_stack((np.zeros(len(x)), values))


def threshold(predicted, actual):
    rows = np.arange(len(actual))
    best = predicted.argmax(axis=1)
    shifted = best > 0
    errors = (predicted - saving(actual))[rows, best][shifted]
    if not len(errors):
        raise ValueError("No recommended shifts in calibration")
    return max(0., np.quantile(errors, 0.90, method="inverted_cdf")), len(errors)


def assess(times, actual, predicted, cutoff=0.):
    rows = np.arange(len(actual))
    candidate = predicted.argmax(axis=1)
    expected = predicted[rows, candidate]
    delay = np.where(expected > cutoff, candidate, 0)
    realized = saving(actual)[rows, delay]
    traces = pd.DataFrame(dict(time=times, candidate=candidate, expected_g=expected,
                               delay=delay, now_g=actual[:, 0], chosen_g=actual[rows, delay],
                               saved_g=realized, oracle_g=actual.min(axis=1)))
    metrics = dict(n=len(rows), shifted=int((delay > 0).sum()), harmful=int((realized < 0).sum()),
                   harmful_pct=100 * (realized < 0).mean(), saved_g=realized.sum(),
                   saved_pct=100 * realized.sum()/actual[:, 0].sum(),
                   mean_delay_h=delay.mean(), regret_g=(traces.chosen_g-traces.oracle_g).mean(),
                   savings_mae_g=np.abs(predicted[:, 1:]-saving(actual)[:, 1:]).mean())
    assert np.all(traces.chosen_g >= traces.oracle_g)
    return metrics, traces


def sensitivity(data):
    rows = []
    ft, fx, fy = period(data["fr"], TEST, END, decisions=True)
    for seed in (7, 42, 123):
        for origin in HASHES:
            _, tx, ty = training_before(data[origin], CAL)
            for kind in (KINDS if origin == "gb" else ("adjacent",)):
                if seed == 42:
                    model = joblib.load(MODELS / f"{origin}_{kind}.joblib")
                else:
                    model = train(kind, tx, ty, seed)
                predictions = predict(kind, model, fx)
                rules = {"no_threshold": 0.}
                if kind == "adjacent":
                    for region in (HASHES if origin == "gb" else ("fr",)):
                        _, cx, cy = period(data[region], CAL, TEST, decisions=True)
                        rules[region], _ = threshold(predict(kind, model, cx), costs(cy))
                for rule, cutoff in rules.items():
                    m, _ = assess(ft, costs(fy), predictions, cutoff)
                    rows.append(dict(seed=seed, origin=origin, model=kind,
                                     calibration=rule, threshold_g=cutoff, **m))
    pd.DataFrame(rows).to_csv(OUT / "seeds.csv", index=False)


def run():
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    data = {r: make_windows(read_hourly(r)) for r in HASHES}
    cv, architecture, scenarios, detail, calibration = [], [], [], [], []
    for month in range(5, 9):
        begin, end = f"2020-{month:02d}-01", f"2020-{month+1:02d}-01"
        tr, xtr, ytr = training_before(data["gb"], begin)
        val, xv, yv = period(data["gb"], begin, end, decisions=True)
        for kind in KINDS:
            model = train(kind, xtr, ytr)
            metrics, _ = assess(val, costs(yv), predict(kind, model, xv))
            cv.append(dict(model=kind, valid_start=begin, valid_end_exclusive=end,
                           last_train_issue=tr[-1], train_n=len(tr), **metrics))
        seasonal = saving(costs(xv[:, 1:9]))
        metrics, _ = assess(val, costs(yv), seasonal)
        cv.append(dict(model="yesterday", valid_start=begin, valid_end_exclusive=end,
                       last_train_issue=None, train_n=0, **metrics))
    saved_models = {}
    for region in HASHES:
        _, xtr, ytr = training_before(data[region], CAL)
        for kind in (KINDS if region == "gb" else ("adjacent",)):
            model = train(kind, xtr, ytr)
            dest = MODELS / f"{region}_{kind}.joblib"
            joblib.dump(model, dest, compress=3)
            saved_models[region, kind] = joblib.load(dest)
    for region in HASHES:
        times, x, y = period(data[region], TEST, END, decisions=True)
        for kind in KINDS:
            pred = predict(kind, saved_models["gb", kind], x)
            metrics, _ = assess(times, costs(y), pred)
            architecture.append(dict(test_region=region, model=kind, **metrics))
        # x holds t-25,...,t-2, then two calendar features.
        seasonal = saving(costs(x[:, 1:9]))
        metrics, _ = assess(times, costs(y), seasonal)
        architecture.append(dict(test_region=region, model="yesterday", **metrics))
    times, x, y = period(data["fr"], TEST, END, decisions=True)
    for label, origin, calibration_region in [
        ("gb_gb", "gb", "gb"), ("gb_fr", "gb", "fr"), ("fr_fr", "fr", "fr")
    ]:
        model = saved_models[origin, "adjacent"]
        ct, cx, cy = period(data[calibration_region], CAL, TEST, decisions=True)
        cp = predict("adjacent", model, cx)
        cutoff, count = threshold(cp, costs(cy))
        _, raw = assess(ct, costs(cy), cp)
        calibration.append(raw.assign(scenario=label))
        pred = predict("adjacent", model, x)
        metrics, trace = assess(times, costs(y), pred, cutoff)
        scenarios.append(dict(scenario=label, threshold_g=cutoff, calibration_n=len(ct),
                              calibration_shifts=count, **metrics))
        detail.append(trace.assign(scenario=label))
    pd.DataFrame(cv).to_csv(OUT / "cv.csv", index=False)
    pd.DataFrame(architecture).to_csv(OUT / "architecture.csv", index=False)
    pd.DataFrame(scenarios).to_csv(OUT / "transfer.csv", index=False)
    pd.concat(detail).to_csv(OUT / "decisions.csv", index=False)
    pd.concat(calibration).to_csv(OUT / "calibration.csv", index=False)
    # Paired circular moving-block bootstrap over calendar days, preserving all
    # intraday decisions and the common dates in both arms of each contrast.
    decisions = pd.concat(detail)
    decisions["day"] = decisions.time.dt.normalize()
    decisions["harm"] = (decisions.saved_g < 0).astype(int)
    daily = decisions.groupby(["day", "scenario"])[["saved_g","harm","now_g"]].sum().unstack()
    n = len(daily)
    rng = np.random.default_rng(42)
    starts = rng.integers(n, size=(3000, (n+6)//7))
    blocks = ((starts[:,:,None]+np.arange(7)) % n).reshape(3000,-1)[:,:n]
    paired = []
    for a,b in [("gb_fr","gb_gb"),("fr_fr","gb_fr")]:
        gain = (daily.saved_g[a]-daily.saved_g[b]).to_numpy()
        denom = daily.now_g[a].to_numpy()
        effects = 100*gain[blocks].sum(axis=1)/denom[blocks].sum(axis=1)
        low, high = np.quantile(effects,[.025,.975])
        paired.append(dict(comparison=f"{a} minus {b}", savings_diff_pp=100*gain.sum()/denom.sum(),
                           lower95_pp=low, upper95_pp=high))
    pd.DataFrame(paired).to_csv(OUT / "paired.csv",index=False)
    (MODELS/"metadata.json").write_text(json.dumps({
        "input": "intensity at t-25,...,t-2; sin(2*pi*hour/24), cos(2*pi*hour/24)",
        "output": {"adjacent":"C(d)-C(d+1), d=0,...,5; prepend zero to cumulative sums for savings",
                   "direct":"C(0)-C(d), d=1,...,6", "intensity":"CI(t),...,CI(t+7)"},
        "thresholds_g": {s["scenario"]:float(s["threshold_g"]) for s in scenarios},
        "source_sha256_lf":HASHES}, indent=2), encoding="utf-8")
    sensitivity(data)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
