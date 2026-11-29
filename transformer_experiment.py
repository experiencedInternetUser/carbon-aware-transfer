"""Reproduce Transformer model selection, roll-forward tests and transfer."""
import argparse
import numpy as np
import pandas as pd
import torch
from scipy.special import ndtri
from scipy.spatial.distance import pdist
from scipy.stats import qmc

import experiment as base
from analog_model import AnalogModel, HISTORY
from transformer_model import LOOKBACK, SeasonalTransformer, model_inputs


OUT = base.OUT / "transformer"
CORRECTIONS = (0.125, 0.25, 0.5, 0.75, 1.0)
SEED = 42


def windows(series):
    times, _, future = base.make_windows(series)
    frame = series.reindex(pd.date_range(series.index[0], series.index[-1], freq="h"))
    slices = np.lib.stride_tricks.sliding_window_view(frame.to_numpy(), LOOKBACK)
    last = frame.index.get_indexer(times - 2 * base.HOUR)
    valid = last >= LOOKBACK - 1
    rows = slices[last[valid] - LOOKBACK + 1]
    complete = np.isfinite(rows).all(axis=1)
    return times[valid][complete], rows[complete], future[valid][complete]


def baseline(subset, model):
    times, history, _ = subset
    return model.predict(history[:, -HISTORY:], times)


def fit_analogs(subset):
    times, history, future = subset
    return AnalogModel().fit(history[:, -HISTORY:], times, base.saving(base.costs(future)))


def training_tensors(subset, analogs):
    times, history, future = subset
    inputs, scale = model_inputs(history, times)
    savings = base.saving(base.costs(future))[:, 1:]
    residual = (savings - baseline(subset, analogs)[:, 1:]) / scale[:, None]
    return (*inputs, torch.from_numpy(residual.astype(np.float32)))


def fit_transformer(train_tensors, epochs):
    torch.manual_seed(SEED)
    model = SeasonalTransformer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.01)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(train_tensors[0]))
        for indices in order.split(256):
            optimizer.zero_grad()
            loss = model.loss(*(values[indices] for values in train_tensors))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
    return model.eval()


def forecast(model, analogs, subset):
    times, history, _ = subset
    inputs, scale = model_inputs(history, times)
    # Preserve the six Gaussian coordinates used in the original Transformer control.
    points = qmc.Sobol(10, scramble=True, seed=SEED).random_base2(7)
    normal = ndtri(points[:, -6:])
    noise = torch.from_numpy(normal.astype(np.float32))
    draws = []
    with torch.inference_mode():
        for start in range(0, len(times), 96):
            batch = (tensor[start:start+96] for tensor in inputs)
            draws.append(model.scenarios(*batch, noise).numpy())
    normalized = np.concatenate(draws)
    correction = normalized.mean(axis=1) * scale[:, None]
    innovations = (normalized - normalized.mean(axis=1, keepdims=True)) * scale[:, None, None]
    return baseline(subset, analogs), correction, innovations


def distribution(parts, weight):
    center, correction, innovations = parts
    prediction = center.copy()
    prediction[:, 1:] += weight * correction
    scenarios = prediction[:, None, 1:] + innovations
    return prediction, scenarios


def probabilistic_metrics(draws, actual):
    ordered = np.sort(draws, axis=1)
    count = draws.shape[1]
    ranks = (2 * np.arange(1, count+1) - count - 1) / count**2
    crps = np.abs(draws - actual[:, None]).mean(axis=1) - (ordered * ranks[None, :, None]).sum(axis=1)
    lo, hi = np.quantile(draws, [.05, .95], axis=1)
    return dict(crps_g=crps.mean(), coverage90_pct=100 * ((actual >= lo) & (actual <= hi)).mean(),
                width90_g=(hi - lo).mean())


def paired_savings(traces):
    columns = ["saved_g", "now_g"]
    daily = traces.groupby([traces.time.dt.normalize(), "model"])[columns].sum().unstack()
    denominator = daily.now_g.transformer.to_numpy()
    n = len(denominator)
    starts = np.random.default_rng(SEED).integers(n, size=(3000, (n + 6) // 7))
    indices = ((starts[:, :, None] + np.arange(7)) % n).reshape(3000, -1)[:, :n]
    rows = []
    for comparator in ("analogs_7d", "uniform_28d"):
        delta = (daily.saved_g.transformer - daily.saved_g[comparator]).to_numpy()
        effects = 100 * delta[indices].sum(axis=1) / denominator[indices].sum(axis=1)
        lo, hi = np.quantile(effects, [.025, .975])
        rows.append(dict(comparator=comparator, diff_pp=100 * delta.sum() / denominator.sum(),
                         lower95_pp=lo, upper95_pp=hi))
    return pd.DataFrame(rows)


def baseline_methods(analogs, subset):
    analog = baseline(subset, analogs)
    m = {"analogs_7d": (analog, None)}
    _, history, _ = subset
    m["yesterday"] = (base.saving(base.costs(history[:, -23:-15])), None)
    # A simple seasonal control with access to all 28 same-hour daily outcomes.
    offsets = LOOKBACK + 1 - 24 * np.arange(1, 29)
    profiles = history[:, offsets[:, None] + np.arange(8)]
    m["uniform_28d"] = (base.saving(base.costs(profiles.mean(axis=1))), None)
    return m


def evaluate(methods, subset):
    times, _, future = subset
    actual = base.costs(future)
    rows, traces = [], []
    for kind, (point, draws) in methods.items():
        metrics, trace = base.assess(times, actual, point)
        if draws is not None:
            metrics.update(probabilistic_metrics(draws, base.saving(actual)[:, 1:]))
        rows.append(dict(model=kind, **metrics))
        traces.append(trace.assign(model=kind))
    return pd.DataFrame(rows), pd.concat(traces)


def load_model(path):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    model = SeasonalTransformer()
    model.load_state_dict(saved["model"])
    return model.eval(), AnalogModel(saved["analog_coefficients"]), saved["correction"]


def select_and_validate(data, epochs):
    scores, folds = [], []
    for month in range(5, 9):
        start, end = f"2020-{month:02d}-01", f"2020-{month+1:02d}-01"
        print(f"GB validation fold: {start}", flush=True)
        training = base.training_before(data, start)
        validation = base.period(data, start, end, decisions=True)
        analogs = fit_analogs(training)
        model = fit_transformer(training_tensors(training, analogs), epochs)
        parts = forecast(model, analogs, validation)
        folds.append((start, validation, baseline_methods(analogs, validation), parts))
        for candidate in (0., *CORRECTIONS):
            point, _ = distribution(parts, candidate)
            times, _, future = validation
            metrics, _ = base.assess(times, base.costs(future), point)
            scores.append(dict(month=start, model="transformer", correction=candidate, **metrics))
    grid = pd.DataFrame(scores)
    # Select the strength of the learned correction by mean MAE across GB validation folds.
    mean_errors = grid.groupby("correction").savings_mae_g.mean()
    selected = float(mean_errors.loc[list(CORRECTIONS)].idxmin())
    reports = []
    for start, subset, methods, parts in folds:
        methods["transformer"] = distribution(parts, selected)
        report, _ = evaluate(methods, subset)
        reports.append(report.assign(start=start, selection_folds=True))
    return selected, grid, pd.concat(reports)


def transfer(models, data, subsets, label):
    rows, details = [], []
    fr_times, _, fr_future = subsets["fr"]
    actual = base.costs(fr_future)
    for origin, calibration_region in (("gb", "gb"), ("gb", "fr"), ("fr", "fr")):
        model, analogs, weight = models[origin]
        cal = base.period(data[calibration_region], base.CAL, base.TEST, decisions=True)
        points, _ = distribution(forecast(model, analogs, cal), weight)
        cutoff, count = base.threshold(points, base.costs(cal[2]))
        points, draws = distribution(forecast(model, analogs, subsets["fr"]), weight)
        metrics, trace = base.assess(fr_times, actual, points, cutoff)
        metrics.update(probabilistic_metrics(draws, base.saving(actual)[:, 1:]))
        fields = dict(period=label, training_region=origin, calibration_region=calibration_region)
        rows.append(dict(**fields, threshold_g=cutoff, calibration_candidates=count,
                         calibration_n=len(cal[0]), **metrics))
        details.append(trace.assign(**fields))
    return pd.DataFrame(rows), pd.concat(details)


def run(epochs):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True, exist_ok=True)
    base.MODELS.mkdir(exist_ok=True)
    data = {region: windows(base.read_hourly(region)) for region in base.HASHES}
    selected, grid, validation = select_and_validate(data["gb"], epochs)
    grid.to_csv(OUT / "selection.csv", index=False)
    validation.to_csv(OUT / "cv.csv", index=False)
    models = {}
    for region in data:
        training = base.training_before(data[region], base.CAL)
        analogs = fit_analogs(training)
        print(f"Final fit: {region}, transformer", flush=True)
        model = fit_transformer(training_tensors(training, analogs), epochs)
        path = base.MODELS / f"{region}_transformer.pt"
        torch.save(dict(model=model.state_dict(), analog_coefficients=analogs.parameters.tolist(),
                        correction=selected), path)
        models[region] = load_model(path)
    tests, transfers, decisions, point_traces = [], [], [], []
    gb_model, gb_analogs, weight = models["gb"]
    for label, start, end in [("test_2020", base.TEST, base.END), ("jan_2021", base.END, "2021-01-09")]:
        subsets = {region: base.period(windows, start, end, decisions=True) for region, windows in data.items()}
        for region, subset in subsets.items():
            methods = baseline_methods(gb_analogs, subset)
            methods["transformer"] = distribution(forecast(gb_model, gb_analogs, subset), weight)
            summary, traces = evaluate(methods, subset)
            tests.append(summary.assign(period=label, region=region))
            point_traces.append(traces.assign(period=label, region=region))
        report, trace = transfer(models, data, subsets, label)
        transfers.append(report)
        decisions.append(trace)
    pd.concat(tests).to_csv(OUT / "test.csv", index=False)
    pd.concat(transfers).to_csv(OUT / "transfer.csv", index=False)
    pd.concat(decisions).to_csv(OUT / "decisions.csv", index=False)
    pd.concat(point_traces).to_csv(OUT / "point_decisions.csv", index=False)
    print(f"Selected on GB folds: {selected}", flush=True)


def write_paired(point_trace):
    comparisons = []
    for region, traces in point_trace[point_trace.period == "test_2020"].groupby("region"):
        comparisons.append(paired_savings(traces).assign(region=region))
    pd.concat(comparisons).to_csv(OUT / "paired.csv", index=False)


def write_risk_report(data):
    rows = []
    model, analogs, strength = load_model(base.MODELS / "gb_transformer.pt")
    for region in data:
        subset = base.period(data[region], base.TEST, base.END, True)
        times, _, future = subset
        point, scenarios = distribution(forecast(model, analogs, subset), strength)
        probability = (scenarios > 0).mean(axis=1)
        targets = base.saving(base.costs(future))[:, 1:] > 0
        brier = ((probability - targets) ** 2).mean()
        allowed = point.copy()
        allowed[:, 1:] = np.where(probability >= .70, point[:, 1:], -1.e12)
        metrics, _ = base.assess(times, base.costs(future), allowed)
        # MAE here would measure masked values; point MAE belongs to test.csv.
        metrics.pop("savings_mae_g")
        rows.append(dict(region=region, model="transformer", probability_min=.70, brier=brier, **metrics))
    pd.DataFrame(rows).to_csv(OUT / "risk.csv", index=False)


def joint_scores(draws, actual):
    size = draws.shape[1]
    distances = np.linalg.norm(draws - actual[:, None], axis=-1).mean(axis=1)
    energy = distances - np.array([pdist(sample).sum() / size**2 for sample in draws])
    left, right = np.triu_indices(draws.shape[-1], 1)
    observed_variogram = np.abs(actual[:, left] - actual[:, right]) ** .5
    simulated_variogram = (np.abs(draws[:, :, left] - draws[:, :, right]) ** .5).mean(axis=1)
    return dict(energy_score_g=energy.mean(),
                variogram_score_g=((simulated_variogram - observed_variogram) ** 2).mean())


def write_joint_report(data):
    weights_path = base.MODELS / "gb_transformer.pt"
    gaussian, analogs, strength = load_model(weights_path)
    calibration = base.period(data["gb"], base.CAL, base.TEST, True)
    point, samples = distribution(forecast(gaussian, analogs, calibration), strength)
    normalized_errors = (base.saving(base.costs(calibration[2]))[:, 1:] - point[:, 1:]) / samples.std(axis=1)
    correlation = np.corrcoef(normalized_errors, rowvar=False)
    cholesky = np.linalg.cholesky(.99 * correlation + .01 * np.eye(6))
    rows = []
    for region in data:
        subset = base.period(data[region], base.TEST, base.END, True)
        actual = base.saving(base.costs(subset[2]))[:, 1:]
        point, independent = distribution(forecast(gaussian, analogs, subset), strength)
        scale = independent.std(axis=1, keepdims=True)
        center = point[:, None, 1:]
        correlated = center + ((independent - center) / scale @ cholesky.T) * scale
        for name, scenarios in [("transformer", independent), 
                                ("transformer_correlated_gaussian", correlated)]:
            rows.append(dict(region=region, model=name, n=len(actual), **joint_scores(scenarios, actual),
                             **probabilistic_metrics(scenarios, actual)))
    pd.DataFrame(rows).to_csv(OUT / "joint.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--diagnostics-only", action="store_true",
                        help="Recompute paired tests and the risk rule from saved outputs.")
    args = parser.parse_args()
    if not args.diagnostics_only:
        run(args.epochs)
    torch.set_num_threads(2)
    write_paired(pd.read_csv(OUT / "point_decisions.csv", parse_dates=["time"]))
    diagnostic_data = {region: windows(base.read_hourly(region)) for region in base.HASHES}
    write_risk_report(diagnostic_data)
    write_joint_report(diagnostic_data)
