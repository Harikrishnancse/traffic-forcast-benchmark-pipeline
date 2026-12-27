"""Two checks that follow up on analysis/eda_pems07m.py for PEMS07M:

  1. Repeated weeks: which sensors contain days that are identical to the same weekday one week earlier (filled-in data).
  2. Simple baselines, scored on exactly the benchmark's test windows (288 -> 288, split 50/10/40) and metrics:
       time of day     : per sensor, the mean or median training speed at that time of day (ignores the input window)
       weekday x time  : the same, separately for each weekday
       previous day    : repeats the 288 input steps
     Only the 22 training days are used to fit them.

Usage (from the repo root):  python analysis/eda_checks.py --out docs/eda_pems07m
Reads <out>/model_results.csv (the model runs to compare with) if it exists. Writes 11_repeated_weeks.png,
12_simple_baselines.png and baseline_results.csv to <out>.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

H, WEEK = 288, 5 * 288
C1, C2, GR = "#2F6F73", "#B5483A", "#8A949E"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

ap = argparse.ArgumentParser()
ap.add_argument("--npz", default="data/PEMS07M/PEMS07M.npz")
ap.add_argument("--out", default="docs/eda_pems07m")
a = ap.parse_args()
X = np.load(a.npz)["data"].astype("float64")
T, N = X.shape
ND = T // H
day, tod = np.repeat(np.arange(ND), H), np.tile(np.arange(H), ND)
wt = ((day + 1) % 5) * H + tod                              # the series starts on a Tuesday

# ---------------- 1. repeated weeks ----------------
eq = np.abs(X[WEEK:] - X[:-WEEK]) < 1e-6
full = eq.reshape(ND - 5, H, N).mean(1) > 0.99              # [day, sensor]: the whole day repeats the week before
cnt = full.sum(0)
print(f"Sensor-days identical to the week before: {full.sum()} of {full.size} ({full.mean():.1%})")
for n in np.argsort(-cnt)[:(cnt > 0).sum()]:
    print(f"  sensor {n}: {cnt[n]} of {ND - 5} days")
worst = int(cnt.argmax())
normal = int(np.argmin(np.abs(X.mean(0) - X[:, worst].mean()) + 100 * (cnt > 0) + np.abs(X.std(0) - X[:, worst].std())))
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
for x, n, t in ((ax[0], normal, f"Sensor {normal}: weeks differ"), (ax[1], worst, f"Sensor {worst}: every week is the same")):
    for w in range(ND // 5):
        x.plot(np.arange(WEEK) / H, X[w * WEEK:(w + 1) * WEEK, n], lw=.8, alpha=.7, color=plt.cm.viridis(w / 8))
    x.set_title(t); x.set_xticks(np.arange(5) + .5, ["Tue", "Wed", "Thu", "Fri", "Mon"]); x.tick_params(axis="x", length=0)
ax[0].set_ylabel("speed (mph), 8 weeks overlaid")
plt.tight_layout(); plt.savefig(os.path.join(a.out, "11_repeated_weeks.png"), dpi=150); plt.close()

# ---------------- 2. simple baselines on the benchmark's test windows ----------------
n_test, n_val_test = int(T * 0.4), int(T * 0.5)             # same rounding as lib/data_process.split_data_by_ratio
train, start = np.arange(T) < T - n_val_test, T - n_test
W = n_test - 2 * H + 1


def profile(key, f):
    return np.stack([f(X[train & (key == k)], axis=0) for k in range(key.max() + 1)])[key]


prev = np.full_like(X, np.nan); prev[H:] = X[:-H]           # step h of the forecast = step h of the input
FORECASTS = {"Time of day, median": profile(tod, np.median), "Time of day, mean": profile(tod, np.mean),
             "Weekday x time, median": profile(wt, np.median), "Weekday x time, mean": profile(wt, np.mean),
             "Previous day": prev}
HORIZONS = (12, 36, 72, 144, 288)
true = X[start + H:]                                        # the forecast steps of the test part
q = np.arange(1, len(true) + 1)
times = np.minimum(np.minimum(q, H), len(true) + 1 - q)     # windows that forecast each step
rows = []
for name, f in FORECASTS.items():
    e = np.abs(f[start + H:] - true)
    w = times[:, None] / (times.sum() * N)
    order = np.argsort(e, axis=None); cum = np.cumsum(np.broadcast_to(w, e.shape).ravel()[order])
    # step h of window i is series step i + h - 1, so MAE@h averages W consecutive steps
    rows.append({"run": name, "MAE_avg": (e * w).sum(), "RMSE_avg": np.sqrt((e ** 2 * w).sum()), "MAPE_avg": (e / true * w).sum(),
                 "MedAE_avg": e.ravel()[order][np.searchsorted(cum, .5)],
                 **{f"MAE@{h}": e[h - 1:h - 1 + W].mean() for h in HORIZONS}, "MAE_aggregated": e.mean()})
with open(os.path.join(a.out, "baseline_results.csv"), "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader()
    wr.writerows({k: v if k == "run" else f"{v:.4f}" for k, v in r.items()} for r in rows)
print(f"\nBaselines on {W} test windows, {int(times.sum()) * N} errors:")
print(f'{"":26s}' + "".join(f"{k:>16s}" for k in list(rows[0])[1:]))
for r in rows:
    print(f'{r["run"]:26s}' + "".join(f"{v:16.3f}" for k, v in r.items() if k != "run"))

path = os.path.join(a.out, "model_results.csv")
if os.path.isfile(path):
    models = [(r["run"], float(r["MAE_avg"]), GR) for r in csv.DictReader(open(path))]
    allr = sorted(models + [(r["run"], r["MAE_avg"], C2) for r in rows], key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.barh([r[0] for r in allr], [r[1] for r in allr], color=[r[2] for r in allr], height=.72)
    for i, r in enumerate(allr):
        ax.text(r[1] + .05, i, f"{r[1]:.3f}", va="center", fontsize=9)
    ax.set_xlabel("Mean MAE (mph), lower is better"); ax.tick_params(axis="y", length=0)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C2), plt.Rectangle((0, 0), 1, 1, color=GR)], labels=["simple baseline", "model"], frameon=False, loc="upper right")
    ax.set_title("Simple baselines and models on the same test windows")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "12_simple_baselines.png"), dpi=150)
