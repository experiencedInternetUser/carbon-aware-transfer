"""Additional comparisons for the paper, after the frozen 2022 evaluation."""
import json

import numpy as np
import pandas as pd

import experiment as base
import holdout_fr_2022 as holdout
from transformer_experiment import baseline_methods, load_model, windows


def paired_risk(decisions):
    savings = decisions.pivot(index="time", columns="model", values="saved_g")
    assert savings.notna().all().all()
    harm = savings.lt(0).astype(int)
    differences = harm.transformer - harm.analogs
    days = pd.date_range(holdout.SPLIT, holdout.END, freq="D", inclusive="left")
    daily = differences.resample("D").agg(["sum", "count"]).reindex(days, fill_value=0)
    n = len(days)
    starts = np.random.default_rng(42).integers(n, size=(3000, (n + 6) // 7))
    indices = ((starts[:, :, None] + np.arange(7)) % n).reshape(3000, -1)[:, :n]
    draws = 100 * daily["sum"].to_numpy()[indices].sum(axis=1) / daily["count"].to_numpy()[indices].sum(axis=1)
    low, high = np.quantile(draws, [.025, .975])
    return dict(diff_pp=100 * differences.mean(), lower95_pp=low, upper95_pp=high)


def uniform_result(times_expected):
    history = holdout.hourly(holdout.CAL_FILE, "2021-12-01", holdout.SPLIT)
    _, analogs, _ = load_model(holdout.WEIGHTS)

    def inputs(series, start, end):
        subset = base.period(windows(series), start, end, decisions=True)
        point, _ = baseline_methods(analogs, subset)["uniform_28d"]
        return subset[0], base.costs(subset[2]), point

    times, costs, point = inputs(history, holdout.START, holdout.SPLIT)
    eligible = []
    for threshold in np.unique(np.r_[0., point.max(axis=1)]):
        stats, _ = base.assess(times, costs, point, threshold)
        if stats["harmful"] <= holdout.RISK * len(times):
            eligible.append((stats["saved_g"], -stats["harmful"], threshold))
    _, _, threshold = max(eligible)
    external = holdout.hourly(holdout.TEST_FILE, holdout.SPLIT, holdout.END)
    times, costs, point = inputs(pd.concat([history, external]), holdout.SPLIT, holdout.END)
    assert times.equals(times_expected)
    stats, _ = base.assess(times, costs, point, threshold)
    return dict(threshold_g=threshold, **stats)


def oracle(rows):
    gains = rows.now_g - rows.oracle_g
    assert (gains >= 0).all() and rows.time.is_unique
    return dict(n=len(rows), shifted=int((gains > 0).sum()), harmful=0,
                saved_g=gains.sum(), saved_pct=100 * gains.sum() / rows.now_g.sum())


if __name__ == "__main__":
    decisions = pd.read_csv(holdout.OUT / "decisions.csv", parse_dates=["time"])
    analogs = decisions.query("model == 'analogs'")
    earlier = pd.read_csv(base.OUT / "transformer/point_decisions.csv")
    earlier = earlier.query("model == 'transformer' and period == 'test_2020' and region == 'fr'")
    results = dict(paired_risk=paired_risk(decisions), uniform_28d=uniform_result(pd.DatetimeIndex(analogs.time)),
                   oracle_fr_2022=oracle(analogs), oracle_fr_2020=oracle(earlier))
    (holdout.OUT / "supplement.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
