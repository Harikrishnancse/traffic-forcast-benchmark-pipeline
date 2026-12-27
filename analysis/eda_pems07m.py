"""
Exploratory data analysis for PEMS07M (PeMSD7(M)): 5-minute traffic speed, 228 sensors, Los Angeles area (Caltrans PeMS).

Inputs (either source for the speed matrix):
  --npz     OpenCity's PEMS07M.npz (key 'data', shape (12672, 228) or (12672, 228, C); channel 0 = speed)
  --v       or the original STGCN file PeMSD7_V_228.csv (no header)
Optional (sections are skipped if missing):
  --w         PeMSD7_W_228.csv  (pairwise road distance in metres; graph built with the STGCN rule: sigma2=0.1, eps=0.5)
  --adj       alternative: a .npy adjacency matrix (nonzero = edge)
  --stations  PeMSD7_M_Station_Info_228.csv (ID, Fwy, Dir, District, Latitude, Longitude)

The files have NO timestamps. The calendar is reconstructed the way OpenCity does it (lib/data_process.py): weekdays only,
starting Tuesday 2012-05-01, 288 five-minute steps per day -> 44 weekdays, 2012-05-01 .. 2012-06-29. Speeds are in mph.
Weekends are absent, so there is no weekday/weekend comparison and "lag 1 day" means "next weekday".

Usage (from the repo root):
  python analysis/eda_pems07m.py --npz data/PEMS07M/PEMS07M.npz --adj data/PEMS07M/PEMS07M_rn_adj.npy --out docs/eda_pems07m
With the original STGCN files, which add the sensor attributes, the map and road distances:
  python analysis/eda_pems07m.py --npz data/PEMS07M/PEMS07M.npz --w PeMSD7_W_228.csv --stations PeMSD7_M_Station_Info_228.csv --out eda_pems07m
Needs: numpy, pandas, matplotlib. Read-only on inputs. Outputs in --out: numbered PNGs, stats_table.csv, eda_summary.txt.
"""
import argparse, os, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
warnings.filterwarnings("ignore")

p = argparse.ArgumentParser()
p.add_argument("--npz"); p.add_argument("--v"); p.add_argument("--w"); p.add_argument("--adj"); p.add_argument("--stations")
p.add_argument("--out", default="eda_pems07m"); a = p.parse_args()
assert a.npz or a.v, "give --npz or --v"
os.makedirs(a.out, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3, GR = "#2F6F73", "#B5483A", "#D9820F", "#8A949E"
log = []
def say(s=""): print(s); log.append(str(s))
def save(name): plt.tight_layout(); plt.savefig(os.path.join(a.out, name), dpi=150); plt.close()
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri"]

# ---------------- 0. load + calendar ----------------
if a.npz:
    d_ = np.load(a.npz)["data"]; X = (d_[:, :, 0] if d_.ndim == 3 else d_).astype("float64")
else:
    X = pd.read_csv(a.v, header=None).values.astype("float64")
T, N = X.shape; assert T % 288 == 0, "expected a whole number of 288-step days"
ND = T // 288
dates = pd.bdate_range("2012-05-01", periods=ND)
tod = np.tile(np.arange(288), ND); day = np.repeat(np.arange(ND), 288); dow = np.repeat(dates.dayofweek.values, 288)
st = pd.read_csv(a.stations, index_col=0) if a.stations else None
if st is not None and len(st) != N: st = None
fwy = st.Fwy.astype(str).values if st is not None else None

# ---------------- 1. integrity ----------------
say(f"== 1. Integrity ==\nSpeed matrix {T} steps x {N} sensors = {ND} weekdays ({dates[0].date()} {DOW[dates[0].dayofweek]} to {dates[-1].date()}), 5-min steps, mph")
say(f"NaNs {int(np.isnan(X).sum())}, zeros {(X==0).mean():.4%}, min {X.min():.1f}, median {np.median(X):.1f}, mean {X.mean():.1f}, p95 {np.percentile(X,95):.1f}, max {X.max():.1f}")
s_ = X.std(0); say(f"Dead sensors (zero variance): {int((s_<1e-6).sum())}")
same = np.zeros_like(X, bool); same[1:] = X[1:] == X[:-1]
d2 = np.zeros_like(X, bool); d2[1:-1] = np.abs(X[2:] - 2 * X[1:-1] + X[:-2]) < 1e-6
fl = same | d2                                           # flat or exactly-linear step: typical of PeMS gap-filling
def longest(b):
    best = cur = 0
    for v in b:
        cur = cur + 1 if v else 0; best = max(best, cur)
    return best
lr_ = np.array([longest(same[:, n]) for n in range(N)])
say(f"Steps identical to the previous step: {same.mean():.1%}; flat-or-linear steps (gap-filling or genuinely steady free flow): {fl.mean():.1%}")
say(f"Longest flat run per sensor (5-min steps): median {int(np.median(lr_))}, max {int(lr_.max())} ({lr_.max()*5/60:.1f} h); sensors with a run over 2 h: {int((lr_>24).sum())}")
dayfl = fl.reshape(ND, 288, N).mean((1, 2))
say(f"Flat-or-linear share by day: min {dayfl.min():.1%}, max {dayfl.max():.1%} on {dates[dayfl.argmax()].date()}")
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].hist(fl.mean(0) * 100, bins=40, color=C1); ax[0].set_xlabel("% flat-or-linear steps, per sensor"); ax[0].set_title("Flat-or-linear share (imputed or steady)")
ax[1].hist(lr_, bins=40, color=C2); ax[1].set_yscale("log"); ax[1].set_xlabel("longest flat run (steps)"); ax[1].set_title("Longest constant stretch")
ax[2].bar(range(ND), dayfl * 100, color=C3); ax[2].set_xlabel("day of series"); ax[2].set_ylabel("% steps"); ax[2].set_title("Flat-or-linear share by day")
save("01_integrity.png")

# ---------------- 2. distributions ----------------
mean_s, std_s, p95 = X.mean(0), X.std(0), np.percentile(X, 95, axis=0); p5 = np.percentile(X, 5, axis=0)
fig, ax = plt.subplots(2, 3, figsize=(12, 7))
ax[0, 0].hist(X.ravel()[::5], bins=70, color=C1); ax[0, 0].set_yscale("log"); ax[0, 0].set_title("All speeds (mph, log y)")
ax[0, 1].hist(mean_s, bins=40, color=C1); ax[0, 1].set_title("Per-sensor mean speed")
ax[0, 2].hist(std_s, bins=40, color=C1); ax[0, 2].set_title("Per-sensor std")
ax[1, 0].scatter(mean_s, std_s, s=10, color=C2); ax[1, 0].set_xlabel("mean"); ax[1, 0].set_ylabel("std")
ax[1, 1].scatter(p95, p5, s=10, color=C2); ax[1, 1].set_xlabel("p95 (free-flow proxy)"); ax[1, 1].set_ylabel("p5")
ax[1, 2].hist(X.min(0), bins=40, color=C3); ax[1, 2].set_title("Per-sensor minimum speed")
save("02_distributions.png")

# ---------------- 3. daily profile ----------------
net = X.mean(1); prof = np.array([net[tod == t].mean() for t in range(288)]); hx = np.arange(288) / 12
spr = np.stack([np.array([X[tod == t, n].mean() for t in range(288)]) for n in range(N)])
lo, hi = np.percentile(spr, 10, axis=0), np.percentile(spr, 90, axis=0)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].fill_between(hx, lo, hi, color=C1, alpha=.2, label="sensor 10-90%"); ax[0].plot(hx, prof, color=C1, lw=2, label="network mean"); ax[0].set_title("Weekday speed profile (mph)"); ax[0].set_xlabel("hour of day"); ax[0].legend(frameon=False)
for d, nm in enumerate(DOW):
    m = dow == d; ax[1].plot(hx, [net[m & (tod == t)].mean() for t in range(288)], label=nm, lw=1)
ax[1].set_title("Network mean by weekday"); ax[1].set_xlabel("hour of day"); ax[1].legend(frameon=False, ncol=2)
for n in np.random.default_rng(0).choice(N, 12, replace=False): ax[2].plot(hx, spr[n], color=GR, lw=.7)
ax[2].plot(hx, prof, color=C2, lw=2); ax[2].set_title("12 random sensors"); ax[2].set_xlabel("hour of day")
save("03_daily_profile.png")
am, pm = prof[5 * 12:11 * 12], prof[14 * 12:20 * 12]
say(f"\n== 2. Temporal ==\nNetwork speed: free-flow around {prof[:4*12].mean():.1f} mph overnight; morning minimum {am.min():.1f} mph at {5+am.argmin()/12:.1f} h; afternoon minimum {pm.min():.1f} mph at {14+pm.argmin()/12:.1f} h")
say(f"Peak/trough ratio {prof.max()/prof.min():.2f}; weekday means (mph): " + ", ".join(f"{nm} {net[dow==d].mean():.1f}" for d, nm in enumerate(DOW)))

# ---------------- 4. heatmaps ----------------
g1 = np.array([[net[(dow == d) & (tod // 12 == h)].mean() for h in range(24)] for d in range(5)])
g2 = np.array([[net[(day == i) & (tod // 12 == h)].mean() for h in range(24)] for i in range(ND)])
fig, ax = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1, 1.2]})
im = ax[0].imshow(g1, aspect="auto", cmap="viridis"); ax[0].set_yticks(range(5)); ax[0].set_yticklabels(DOW); ax[0].set_xlabel("hour"); ax[0].set_title("Weekday x hour (mph)"); plt.colorbar(im, ax=ax[0])
im = ax[1].imshow(g2.T, aspect="auto", cmap="viridis"); ax[1].set_xlabel("day of series (0 = 2012-05-01)"); ax[1].set_ylabel("hour"); ax[1].set_title("Hour x day (mph)"); plt.colorbar(im, ax=ax[1])
save("04_heatmaps.png")

# ---------------- 5. daily series & anomalous days ----------------
dm = np.array([net[day == i].mean() for i in range(ND)]); mad = np.median(np.abs(dm - np.median(dm))) * 1.4826 or 1; z = (dm - np.median(dm)) / mad
topi = np.argsort(-np.abs(z))[:5]
fig, ax = plt.subplots(figsize=(11, 3.4)); ax.plot(range(ND), dm, color=C2, marker="o", ms=3)
for i in range(ND):
    if dates[i].dayofweek == 0: ax.axvline(i, color="#E3E7EA", lw=.8, zorder=0)
ax.scatter(topi, dm[topi], color="k", zorder=3); ax.set_xlabel("day of series (grid lines = Mondays)"); ax.set_ylabel("daily mean speed (mph)"); save("05_daily_series.png")
say("\nMost unusual days (robust z of daily network mean speed):")
for i in topi: say(f"  {dates[i].date()} {DOW[dates[i].dayofweek]} z={z[i]:+.1f}, mean {dm[i]:.1f} mph")
mem = np.where(dates == pd.Timestamp("2012-05-28"))[0]
if len(mem): say(f"  (2012-05-28 was Memorial Day: z={z[mem[0]]:+.1f}, mean {dm[mem[0]]:.1f} mph vs median day {np.median(dm):.1f}; if it stands out, the reconstructed calendar is probably right)")

# ---------------- 6. autocorrelation ----------------
key = dow * 288 + tod; clim = np.zeros((5 * 288, N)); cnt = np.zeros(5 * 288); np.add.at(clim, key, X); np.add.at(cnt, key, 1); R = X - (clim / cnt[:, None])[key]
def acf(x, L):
    x = x - x.mean(); f = np.fft.rfft(x, 2 * len(x)); c = np.fft.irfft(f * np.conj(f))[:L + 1]; return c / c[0]
L = 3 * 288; aN, aR = acf(net, L), acf(R.mean(1), L)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].plot(np.arange(L + 1) / 288, aN, color=C1); ax[0].set_title("ACF, network mean speed"); ax[0].set_xlabel("lag (weekdays)")
ax[1].plot(np.arange(L + 1) / 288, aR, color=C2); ax[1].set_title("ACF after removing weekday x time-of-day profile"); ax[1].set_xlabel("lag (weekdays)")
save("06_autocorrelation.png")
lags = (1, 3, 6, 12, 36, 288); per = np.array([[np.corrcoef(R[:-l, n], R[l:, n])[0, 1] for l in lags] for n in range(N)])
say(f"\nACF network mean: 1 day {aN[288]:.2f}, 2 days {aN[576]:.2f}")
say("Residual (calendar removed) autocorrelation, median over sensors: " + ", ".join(f"{l*5} min {np.median(per[:, i]):.2f}" for i, l in enumerate(lags)))
r2 = 1 - R.var(0) / X.var(0); say(f"Share of variance explained by weekday x time-of-day profile: min {r2.min():.2f}, median {np.median(r2):.2f}, max {r2.max():.2f}")

# ---------------- 7. congestion ----------------
cong = X < 0.6 * p95[None, :]                         # congested = below 60% of the sensor's own p95 speed
cs = np.array([cong[tod == t].mean() for t in range(288)])
sl_pm = 1 - np.median(X[(tod >= 16 * 12) & (tod < 19 * 12)], 0) / p95; sl_am = 1 - np.median(X[(tod >= 6 * 12) & (tod < 9 * 12)], 0) / p95
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].plot(hx, cs * 100, color=C2); ax[0].set_title("% of sensor-steps congested (<60% of own p95)"); ax[0].set_xlabel("hour of day")
ax[1].hist(sl_am, bins=30, alpha=.6, color=C1, label="6-9 h"); ax[1].hist(sl_pm, bins=30, alpha=.6, color=C2, label="16-19 h"); ax[1].set_xlabel("typical slowdown vs own p95"); ax[1].legend(frameon=False)
ax[2].scatter(p95, sl_pm, s=10, color=C3); ax[2].set_xlabel("free-flow proxy p95 (mph)"); ax[2].set_ylabel("16-19 h slowdown")
save("07_congestion.png")
say(f"\n== 3. Congestion ==\nCongested share peaks at {100*cs.max():.1f}% of sensor-steps around {cs.argmax()/12:.1f} h; overall {cong.mean():.1%}")
say(f"Typical slowdown vs own p95: 6-9 h median {np.median(sl_am):.2f}, 16-19 h median {np.median(sl_pm):.2f}; sensors slowed more than 40% in the afternoon: {int((sl_pm>.4).sum())}")

# ---------------- 8. sensor attributes ----------------
say("\n== 4. Sensors ==")
if st is not None:
    top = st.Fwy.astype(str).value_counts().index[:6]
    grp = pd.DataFrame({"fwy": fwy, "dir": st.Dir.values, "mean_speed": mean_s, "slow_pm": sl_pm}).groupby("fwy").agg(n=("mean_speed", "size"), mean_speed=("mean_speed", "mean"), slow_pm=("slow_pm", "mean")).round(2).sort_values("n", ascending=False)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].boxplot([mean_s[fwy == t] for t in top]); ax[0].set_xticklabels(top); ax[0].set_xlabel("freeway"); ax[0].set_ylabel("mean speed")
    ax[1].boxplot([sl_pm[fwy == t] for t in top]); ax[1].set_xticklabels(top); ax[1].set_xlabel("freeway"); ax[1].set_ylabel("16-19 h slowdown")
    ax[2].hist([mean_s[st.Dir.values == dd] for dd in ("N", "S", "E", "W")], bins=15, label=["N", "S", "E", "W"]); ax[2].legend(frameon=False); ax[2].set_xlabel("mean speed by direction")
    save("08_sensor_attributes.png")
    say(f"Sensors per freeway (top 8) with mean speed and 16-19 h slowdown:\n" + grp.head(8).to_string())
else: say("(no --stations file: freeway attributes and map skipped)")

# ---------------- 9. graph + map ----------------
E = None; W = None
if a.w:
    W = pd.read_csv(a.w, header=None).values.astype(float); Ws = (W / 10000) ** 2; K = np.exp(-Ws / 0.1); E = (K >= 0.5) & ~np.eye(N, dtype=bool)
elif a.adj:
    A_ = np.load(a.adj); E = (A_ > 0) & ~np.eye(N, dtype=bool); E = E | E.T
if E is not None:
    deg = E.sum(1); reach = np.eye(N, dtype=bool); front = reach.copy(); hop = np.full((N, N), np.inf); np.fill_diagonal(hop, 0)
    for k_ in range(1, N):
        front = ((front.astype(int) @ E.astype(int)) > 0) & ~reach
        if not front.any(): break
        hop[front] = k_; reach |= front
    comp = len(set(tuple(np.where(np.isfinite(hop[i]))[0]) for i in range(N)))
    sizes = sorted({tuple(np.where(np.isfinite(hop[i]))[0]) for i in range(N)}, key=len, reverse=True); csz = [len(c) for c in sizes]
    say(f"\nGraph ({'STGCN rule on road distance (<= ~2.6 km)' if a.w else 'adjacency file'}): {int(E.sum()//2)} undirected edges, degree mean {deg.mean():.1f} (min {deg.min()}, max {deg.max()}), isolated sensors {int((deg==0).sum())}, connected components {comp} (sizes {csz[:6]}{'...' if len(csz)>6 else ''})")
if st is not None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    lon, lat = st.Longitude.values, st.Latitude.values
    for j, (v, cm, nm) in enumerate(((mean_s, "viridis", "Mean speed (mph)"), (sl_pm, "magma_r", "16-19 h slowdown"))):
        if E is not None:
            ii, jj = np.where(np.triu(E)); ax[j].add_collection(LineCollection([[(lon[i], lat[i]), (lon[k], lat[k])] for i, k in zip(ii, jj)], colors="#C9CED3", linewidths=.6, zorder=1))
        sc = ax[j].scatter(lon, lat, c=v, cmap=cm, s=18, zorder=2); plt.colorbar(sc, ax=ax[j], shrink=.7); ax[j].set_title(nm); ax[j].set_aspect("equal"); ax[j].axis("off")
    save("09_network_map.png")

# ---------------- 10. does the graph carry information? ----------------
Cr = np.corrcoef(R.T); Cw = np.corrcoef(X.T); iu = np.triu_indices(N, 1); cr, cw = Cr[iu], Cw[iu]
say("\n== 5. Do sensors move together beyond the calendar? ==")
say(f"Mean pairwise correlation: raw {cw.mean():.2f}, calendar removed {cr.mean():.2f} (range {cr.min():.2f} to {cr.max():.2f})")
if E is not None:
    h_ = hop[iu]; ed = E[iu]
    mh = [cr[h_ == q].mean() for q in range(1, 9) if (h_ == q).any()]; un = cr[np.isinf(h_)]
    say(f"Residual corr: linked pairs {cr[ed].mean():.3f}, unlinked {cr[~ed].mean():.3f}; by hop 1..{len(mh)}: " + ", ".join(f"{m:.2f}" for m in mh) + (f"; unreachable {un.mean():.2f} (n={len(un)})" if len(un) else ""))
    dist_ = W[iu] / 1000 if W is not None else None
    ncol = 3 if dist_ is not None else 2
    fig, ax = plt.subplots(1, ncol, figsize=(13 * ncol / 3, 3.8))
    ax[0].hist(cr[ed], bins=40, alpha=.7, color=C2, density=True, label="linked"); ax[0].hist(cr, bins=40, alpha=.5, color=GR, density=True, label="all pairs"); ax[0].legend(frameon=False); ax[0].set_xlabel("residual correlation")
    ax[1].plot(range(1, len(mh) + 1), mh, "o-", color=C2); ax[1].set_xlabel("hops in graph"); ax[1].set_ylabel("mean residual corr.")
    if dist_ is not None:
        ax[2].scatter(dist_[~ed], cr[~ed], s=2, alpha=.15, color=GR); ax[2].scatter(dist_[ed], cr[ed], s=3, alpha=.4, color=C2); ax[2].set_xlabel("road distance (km)"); ax[2].set_ylabel("residual corr.")
        say(f"Spearman(residual corr, road distance) = {pd.Series(cr).corr(pd.Series(dist_), method='spearman'):+.2f}")
    save("10_graph_information.png")
else: say("(no --w / --adj: graph analysis skipped)")

rows = pd.DataFrame(dict(sensor=np.arange(N), mean=mean_s, std=std_s, p5=p5, p95=p95, min=X.min(0), flat_or_linear_share=fl.mean(0), longest_flat_steps=lr_, calendar_r2=r2, slowdown_am=sl_am, slowdown_pm=sl_pm))
if st is not None: rows.insert(1, "station_id", st.ID.values); rows.insert(2, "freeway", fwy); rows.insert(3, "dir", st.Dir.values)
rows.round(3).to_csv(os.path.join(a.out, "stats_table.csv"), index=False)
open(os.path.join(a.out, "eda_summary.txt"), "w").write("\n".join(log)); say(f"\nWrote {len(os.listdir(a.out))} files to {a.out}")