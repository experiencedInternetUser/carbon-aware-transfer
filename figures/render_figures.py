"""Generate the three manuscript figures from saved results and the GB checkpoint.

Run from the repository root: python figures/render_figures.py
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import experiment as base
import transformer_experiment as experiment

FIG = ROOT / "figures"
RESULTS = ROOT / "results"
HOLDOUT = RESULTS / "holdout_fr_2022"
INK = "#202020"
GRAY = "#606060"
GRID = "#d9d9d9"
plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 9, "mathtext.fontset": "dejavuserif",
    "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": GRAY,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .65,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "svg.fonttype": "path",
    "svg.hashsalt": "carbon-aware-transfer", "savefig.facecolor": "white",
})


def number(value, decimals=2, signed=False):
    fmt = ("+" if signed else "") + f".{decimals}f"
    return format(value, fmt).replace(".", ",").replace("-", "−")


def panel(fig, x, y, letter, title):
    fig.text(x, y, f"({letter})  {title}", weight="bold", fontsize=10, va="top")


def export(fig, stem):
    fig.savefig(FIG / f"{stem}.png", dpi=320)
    fig.savefig(FIG / f"{stem}.svg", metadata={"Date": None})
    plt.close(fig)


def architecture():
    torch.set_num_threads(2)
    model, analogs, weight = experiment.load_model(base.MODELS / "gb_transformer.pt")
    block = base.period(experiment.windows(base.read_hourly("fr")), base.TEST, base.END, True)
    sample = tuple(column[:1] for column in block)
    parts = experiment.forecast(model, analogs, sample)
    point, draws = experiment.distribution(parts, weight)
    prediction = point[0, 1:]
    actual = base.saving(base.costs(sample[2]))[0, 1:]
    low, high = np.quantile(draws[0], [.05, .95], axis=0)
    transfer = pd.read_csv(RESULTS / "transformer/transfer.csv")
    cutoff = transfer.query("period=='test_2020' and training_region=='gb' and calibration_region=='fr'").threshold_g.item()
    assert sample[0][0] == pd.Timestamp("2020-09-15") and weight == .5
    fig = plt.figure(figsize=(8.4, 3.95))
    panel(fig, .022, .97, "а", "Формирование рекомендации")
    panel(fig, .52, .97, "б", "Экономия при задержке старта")
    flow = fig.add_axes([.015, .06, .467, .82], xlim=(0, 1), ylim=(0, 1))
    flow.axis("off")

    def node(x, y, width, height, title, body):
        flow.add_patch(Rectangle((x, y), width, height, fc="white", ec=GRAY, lw=.8))
        flow.text(x + width / 2, y + height * .71, title, ha="center", va="center", weight="bold", fontsize=8.3)
        flow.text(x + width / 2, y + height * .34, body, ha="center", va="center", fontsize=8.1, linespacing=1.27)

    def arrow(x1, y1, x2, y2):
        flow.annotate("", (x2, y2), (x1, y1),
                      arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=.8, shrinkA=1, shrinkB=1))

    node(.01, .70, .45, .25, "Исторические аналоги", "7 дней, взвешивание\nдля каждого сдвига")
    node(.52, .70, .47, .25, "Transformer", "28 дней, 15 токенов\n2 слоя, 4 головы")
    arrow(.24, .70, .31, .57)
    arrow(.75, .70, .69, .57)
    node(.09, .34, .82, .23, "Оценка экономии для 6 задержек",
         "Прогноз = аналоги + 0,5 × поправка\nРазброс ошибки задаёт Transformer")
    arrow(.30, .34, .24, .22)
    arrow(.69, .34, .75, .22)
    node(.01, .01, .45, .21, "Порог в граммах", "Лучший прогноз\nвыше порога")
    node(.52, .01, .47, .21, "Правило 70%", "Выигрыш минимум в\n70% из 128 сценариев")

    ax = fig.add_axes([.602, .18, .37, .60])
    delays = np.arange(1, 7)
    ax.axhline(0, color=GRAY, lw=.75)
    ax.axhline(cutoff, color=GRAY, ls=(0, (4, 3)), lw=1)
    ax.text(5.98, cutoff + .5, f"Порог {number(cutoff)} г", ha="right", va="bottom", fontsize=8)
    ax.errorbar(delays - .08, prediction, yerr=[prediction - low, high - prediction],
                fmt="o", ls="none", ms=4, color=INK, elinewidth=1, capsize=3, label="Прогноз и 90%-й интервал")
    ax.plot(delays + .08, actual, "s", ms=4, mfc="white", mec=INK, label="По архиву")
    ax.set(xlim=(.5, 6.5), ylim=(-14, 10), xticks=delays, yticks=[-10, -5, 0, 5, 10],
           xlabel="Задержка старта, ч", ylabel="Экономия, г CO₂-экв.")
    ax.legend(loc="lower left", bbox_to_anchor=(-.1, 1.005), ncol=2, handletextpad=.3,
              columnspacing=.7, fontsize=7.6, borderaxespad=0)
    export(fig, "transformer-architecture")


def protocol():
    scores = pd.read_csv(RESULTS / "transformer/test.csv")
    free = scores.query("period=='test_2020' and region=='fr' and model=='transformer'").iloc[0]
    risk = pd.read_csv(RESULTS / "transformer/risk.csv").query("region=='fr' and model=='transformer'").iloc[0]
    transfers = pd.read_csv(RESULTS / "transformer/transfer.csv").query("period=='test_2020'").set_index(
        ["training_region", "calibration_region"])
    tests = pd.read_csv(HOLDOUT / "test.csv").set_index("model")
    extra = json.loads((HOLDOUT / "supplement.json").read_text())
    rows = [
        ("Британская модель, порог 0 г", free, "o"),
        ("Британская модель, правило 70%", risk, "o"),
        ("Британская модель, британский порог", transfers.loc["gb", "gb"], "o"),
        ("Британская модель, французский порог", transfers.loc["gb", "fr"], "o"),
        ("Французская модель и порог", transfers.loc["fr", "fr"], "o"),
        ("Оракул", extra["oracle_fr_2020"], "D"),
        ("Исторические аналоги", tests.loc["analogs"], "o"),
        ("Аналоги + Transformer", tests.loc["transformer"], "o"),
        ("Среднее за 28 дней", extra["uniform_28d"], "s"),
        ("Оракул", extra["oracle_fr_2022"], "D"),
    ]
    fig = plt.figure(figsize=(8.4, 5.05))
    y = [1, 2, 3, 4, 5, 6, 8.5, 9.5, 10.5, 11.5]
    labels = fig.add_axes([.023, .16, .370, .71])
    labels.set(xlim=(0, 1), ylim=(12.1, -.2))
    labels.axis("off")
    labels.text(0, 0, "Франция, 2020 г. (n = 431)", weight="bold", fontsize=9.3)
    labels.text(0, 7.5, "Франция, 2022 г. (n = 1285)", weight="bold", fontsize=9.3)
    for yy, (label, row, marker) in zip(y, rows):
        labels.text(.02, yy, label, va="center", fontsize=8.4)
    panel(fig, .413, .95, "а", "Экономия")
    panel(fig, .725, .95, "б", "Вредные переносы")
    for x, field, limit, ticks, xlabel in [
        (.415, "saved_pct", 10, [0, 2, 4, 6, 8], "Доля выбросов, %"),
        (.733, "risk", 25, [0, 5, 10, 15, 20], "Доля всех задач, %"),
    ]:
        ax = fig.add_axes([x, .16, .25, .71], sharey=labels)
        ax.set(xlim=(-.5, limit), xticks=ticks, xlabel=xlabel)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, linewidth=.55)
        ax.set_axisbelow(True)
        if field == "risk":
            ax.vlines(5, 7.9, 12, ls="--", color=INK, lw=1.1)
        for yy, (_, row, marker) in zip(y, rows):
            value = row["saved_pct"] if field == "saved_pct" else 100 * row["harmful"] / row["n"]
            ax.plot(value, yy, marker, mec=INK, mfc=INK if marker=="o" else "white", ms=4.2)
            ax.annotate(number(value), (value, yy), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.8)
    export(fig, "transfer-pipeline")


def differences():
    saved = json.loads((HOLDOUT / "comparison.json").read_text())
    risk = json.loads((HOLDOUT / "supplement.json").read_text())["paired_risk"]
    traces = pd.read_csv(HOLDOUT / "decisions.csv")
    a = traces.query("model=='analogs'").set_index("time")
    t = traces.query("model=='transformer'").set_index("time")
    assert a.index.equals(t.index) and a.index.is_unique
    gain = t.saved_g - a.saved_g
    groups = [(t.delay > 0) & (a.delay == 0), (a.delay > 0) & (t.delay == 0),
              (a.delay > 0) & (t.delay > 0) & (a.delay != t.delay)]
    counts = [int(g.sum()) for g in groups]
    sums = [gain[g].sum() for g in groups]
    assert np.isclose(sum(sums), gain.sum()) and np.isclose(100 * gain.sum() / a.now_g.sum(), saved["diff_pp"])
    assert np.isclose(100*((t.saved_g < 0).mean() - (a.saved_g < 0).mean()), risk["diff_pp"])
    fig = plt.figure(figsize=(8.4, 4.95))
    panel(fig, .022, .97, "а", "Парные разности между системами")
    ax = fig.add_axes([.335, .665, .375, .175], ylim=(-.55, 1.55), xlim=(-.95, 1.4))
    ax.axvline(0, color=GRAY, ls="--", lw=.8)
    ax.set_yticks([1, 0], labels=["Экономия", "Доля вредных переносов"])
    for yy, row in [(1, saved), (0, risk)]:
        lo, hi, est = (row[k] for k in ("lower95_pp", "upper95_pp", "diff_pp"))
        ax.errorbar(est, yy, xerr=[[est-lo], [hi-est]], color=INK, fmt="o", ms=4, capsize=3)
        ax.text(1.045, yy, f"{number(est, signed=True)}  [{number(lo, signed=True)}; {number(hi, signed=True)}]",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8.4)
    ax.text(1.045, 1.32, "Оценка [95% ДИ]", transform=ax.transAxes, fontsize=8.3)
    ax.set_xticks([-.5, 0, .5, 1])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: number(x, 1) if x % 1 else str(int(x))))
    ax.set_xlabel("Transformer минус аналоги, п. п.")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=10)

    panel(fig, .022, .49, "б", "Вклад решений с разным временем старта")
    bx = fig.add_axes([.335, .13, .59, .26], ylim=(2.55, -.55), xlim=(-165, 235))
    bx.axvline(0, color=GRAY, lw=.8)
    labels = ["Перенос только у Transformer", "Перенос только у аналогов", "Обе системы отложили старт"]
    for i, val in enumerate(sums):
        bx.hlines(i, min(0, val), max(0, val), color=GRAY, lw=1.8)
        bx.plot(val, i, "o", color=INK, ms=4.6)
        bx.annotate(number(val,signed=True), (val,i), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5,
                    bbox=dict(facecolor="white",edgecolor="none",pad=.35))
    bx.set_yticks(range(3), labels=[f"{label} (n = {n})" for label,n in zip(labels,counts)])
    bx.tick_params(axis="y", length=0, pad=8, labelsize=8)
    bx.set_xticks([-150, -100, -50, 0, 50, 100, 150, 200])
    bx.set_xlabel("Дополнительная экономия Transformer, г CO₂-экв.")
    bx.spines["left"].set_visible(False)
    export(fig, "holdout-decisions")


if __name__ == "__main__":
    architecture()
    protocol()
    differences()
