"""Bayesian storm-surge model for Danish harbours (DMI open tide-gauge data).

Hierarchical GEV (generalised extreme value) model of storm-season maximum water
level, with a slow trend for sea-level rise. Fits the model, answers the "what if"
questions, and writes results/results.json and figures/*.png.

Run: python model.py   (about 5-10 minutes on a laptop)
"""
import json
from pathlib import Path

import arviz as az
import matplotlib
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
OUT, FIG = ROOT / "results", ROOT / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
NOW = 2026          # "today": the 2026/27 storm season
REF = 2000          # trend is centred on the 2000/01 season
SEED = 20261207


def load():
    df = pd.read_csv(ROOT / "data" / "annual_maxima.csv", dtype={"station": str})
    return df[df.keep].reset_index(drop=True)


# ---------------------------------------------------------------- the model
def gev_logp(x, mu, sigma, xi):
    z = (x - mu) / sigma
    t = 1 + xi * z
    safe_t = pt.switch(t > 0, t, 1.0)
    # Gumbel limit when xi ~ 0 avoids 0/0
    small = pt.abs(xi) < 1e-5
    xi_s = pt.switch(small, 1.0, xi)
    lp_gev = -pt.log(sigma) - (1 + 1 / xi_s) * pt.log(safe_t) - safe_t ** (-1 / xi_s)
    lp_gum = -pt.log(sigma) - z - pt.exp(-z)
    lp = pt.switch(small, lp_gum, lp_gev)
    return pt.switch(t > 0, lp, -np.inf)


# Human knowledge, written down as priors. Each line can be argued with and changed.
PRIORS = dict(
    mu_mean=150.0, mu_sd=75.0,        # typical annual max level in a Danish harbour: 1-2.5 m above DVR90
    log_sigma=np.log(25), log_sigma_sd=0.5,   # year-to-year spread of maxima: tens of cm
    sea_rise=0.32,                    # absolute sea-level rise in Danish waters 1990-2006: 3.2 mm/yr (KMS, SSC2010 abstract 108)
    trend_sd=0.1,                     # how far the regional average may differ from that, cm/yr
    xi_mean=0.0, xi_sd=0.1,           # tail shape: surges are bounded-ish; no wild heavy tail expected
)


def uplift(lat):
    """Land uplift, cm/yr: 0.061 at Esbjerg (55.46 N) to 0.208 at Frederikshavn (57.44 N),
    linear in latitude (KMS, SSC2010 abstract 108: GPS + levelling at Danish tide gauges). Northern Denmark is still
    rising after the last ice age, so its relative sea-level rise is smaller."""
    return 0.061 + (lat - 55.46) * (0.208 - 0.061) / (57.44 - 55.46)


def fit(df, priors=PRIORS, draws=1000, tune=1000, seed=SEED):
    stations = sorted(df.station.unique())
    lat = pd.read_csv(ROOT / "data" / "stations.csv", dtype={"station": str}).set_index("station").lat
    expected_trend = np.array([priors["sea_rise"] - uplift(lat.get(s, 55.46)) for s in stations])
    s_idx = df.station.map({s: i for i, s in enumerate(stations)}).to_numpy()
    yr = (df.season.to_numpy() - REF).astype(float)
    p = priors
    with pm.Model(coords={"station": stations}) as m:
        mu0 = pm.Normal("mu0", p["mu_mean"], p["mu_sd"], dims="station")
        # relative sea-level trend: sea-level rise minus local land uplift, plus a shared
        # correction and small station deviations learned from the data
        trend_all = pm.Normal("trend_all", 0, p["trend_sd"])
        trend_tau = pm.HalfNormal("trend_tau", 0.1)
        trend = pm.Deterministic("trend", expected_trend + trend_all + trend_tau * pm.Normal("trend_z", 0, 1, dims="station"),
                                 dims="station")
        # spread and tail shape: partial pooling, so short records borrow from long ones
        ls_mean = pm.Normal("log_sigma_mean", p["log_sigma"], p["log_sigma_sd"])
        ls_tau = pm.HalfNormal("log_sigma_tau", 0.3)
        sigma = pm.Deterministic("sigma", pt.exp(ls_mean + ls_tau * pm.Normal("ls_z", 0, 1, dims="station")), dims="station")
        xi_mean = pm.Normal("xi_mean", p["xi_mean"], p["xi_sd"])
        xi_tau = pm.HalfNormal("xi_tau", 0.05)
        xi = pm.Deterministic("xi", xi_mean + xi_tau * pm.Normal("xi_z", 0, 1, dims="station"), dims="station")
        mu = mu0[s_idx] + trend[s_idx] * yr
        pm.Potential("lik", gev_logp(df.max_cm.to_numpy(), mu, sigma[s_idx], xi[s_idx]).sum())
        # start every chain inside the GEV support (no jitter), at each station's median maximum
        start = {"mu0": df.groupby("station").max_cm.median().reindex(stations).to_numpy()}
        idata = pm.sample(draws, tune=tune, chains=4, cores=2, target_accept=0.99, init="adapt_diag",
                          initvals=start, random_seed=seed, progressbar=False)
    return idata, stations


def post(idata):
    """Posterior draws as plain arrays: (draws, stations)."""
    p = az.extract(idata)
    return {k: p[k].to_numpy().T for k in ["mu0", "trend", "sigma", "xi"]}


def mu_at(d, season):
    return d["mu0"] + d["trend"] * (season - REF)


def return_level(d, T, season=NOW, shift=0.0):
    """Level exceeded on average once every T years, in the given season."""
    y = -np.log(1 - 1 / T)
    return mu_at(d, season) + shift + d["sigma"] / d["xi"] * (y ** (-d["xi"]) - 1)


def p_exceed(d, x, season=NOW, shift=0.0):
    """Probability that the season maximum exceeds x (cm). x broadcasts over stations."""
    z = (x - mu_at(d, season) - shift) / d["sigma"]
    t = np.clip(1 + d["xi"] * z, 1e-12, None)
    return 1 - np.exp(-t ** (-1 / d["xi"]))


def summ(a, q=(5, 50, 95)):
    lo, med, hi = np.percentile(a, q, axis=0)
    return lo, med, hi


# ------------------------------------------------------------ what-if questions
def main():
    df = load()
    names = df.drop_duplicates("station").set_index("station").name.to_dict()
    idata, stations = fit(df)
    d = post(idata)
    summary = az.summary(idata)
    ex = az.extract(idata)
    R = {"n_obs": int(len(df)), "n_stations": len(stations),
         "seasons": [int(df.season.min()), int(df.season.max())],
         "diagnostics": {"max_rhat": float(summary.r_hat.max()),
                         "min_ess_bulk": float(summary.ess_bulk.min()),
                         "divergences": int(idata.sample_stats.diverging.sum())},
         "global": {k: [round(float(v), 3) for v in np.percentile(ex[k].to_numpy(), [5, 50, 95])]
                    for k in ["trend_all", "xi_mean"]},
         "trend": {s: [round(float(v), 3) for v in np.percentile(d["trend"][:, i], [5, 50, 95])] for i, s in enumerate(stations)}}
    nm = [names[s] for s in stations]
    rec = df.groupby("station").max_cm.max().reindex(stations).to_numpy()

    # Q1: the 100-year (and 20-year) water level today, with honest error bars
    rl100, rl20 = return_level(d, 100), return_level(d, 20)
    lo, med, hi = summ(rl100)
    lo20, med20, hi20 = summ(rl20)
    R["q1_return_levels"] = [dict(station=s, name=n, record=float(r), rl20=[float(a), float(b), float(c)],
                                  rl100=[float(x), float(y), float(z)])
                             for s, n, r, a, b, c, x, y, z in zip(stations, nm, rec, lo20, med20, hi20, lo, med, hi)]

    # Q2: + 20 cm mean sea level. How often does today's 100-year level come back?
    p_new = p_exceed(d, rl100, shift=20.0)
    T_new = 1 / p_new
    R["q2_plus20cm"] = [dict(station=s, name=n, T=[float(v) for v in summ(T_new[:, i])])
                        for i, (s, n) in enumerate(zip(stations, nm))]

    # Q3: chance that each harbour beats its own measured record in the next 10 seasons
    q3 = []
    for i, s in enumerate(stations):
        di = {k: v[:, i] for k, v in d.items()}
        survive = np.ones(len(d["mu0"]))
        for season in range(NOW, NOW + 10):
            survive *= 1 - p_exceed(di, rec[i], season=season)
        q3.append(dict(station=s, name=names[s], record=float(rec[i]),
                       record_season=int(df[(df.station == s)].sort_values("max_cm").season.iloc[-1]),
                       p10=[float(v) for v in summ(1 - survive)]))
    R["q3_next10y"] = q3

    # Q5: where is uncertainty largest? width of the 90% interval for the 100-year level
    width = hi - lo
    order = np.argsort(-width)
    R["q5_uncertainty"] = [dict(station=stations[i], name=nm[i], width=float(width[i]),
                                n_seasons=int((df.station == stations[i]).sum())) for i in order]

    # Q4: the October 2023 Baltic storm. How rare did it look *before* it happened?
    pre = df[df.season <= 2022]
    idata_pre, st_pre = fit(pre)
    dp = post(idata_pre)
    q4 = []
    for s in ["31573", "31616", "26457"]:
        row = df[(df.station == s) & (df.season == 2023)]
        if row.empty or s not in st_pre:
            continue
        x = float(row.max_cm.iloc[0])
        i, j = st_pre.index(s), stations.index(s)
        T_before = 1 / p_exceed({k: v[:, i] for k, v in dp.items()}, x, season=2023)
        T_after = 1 / p_exceed({k: v[:, j] for k, v in d.items()}, x, season=2023)
        q4.append(dict(station=s, name=names[s], level=x, time=row.t.iloc[0],
                       record_before=float(pre[pre.station == s].max_cm.max()),
                       T_before=[float(v) for v in summ(T_before)],
                       T_after=[float(v) for v in summ(T_after)],
                       rl100_before=[float(v) for v in summ(return_level({k: v[:, i] for k, v in dp.items()}, 100))],
                       rl100_after=[float(v) for v in summ(rl100[:, j])]))
    R["q4_oct2023"] = q4

    # Q6: what if the expert's view of the tail is different? (prior sensitivity)
    q6, tails = {}, {}
    for label, key, xm in [("lighter tail (xi = -0.1)", "lighter", -0.1), ("heavier tail (xi = +0.1)", "heavier", 0.1)]:
        idata_s, _ = fit(df, priors={**PRIORS, "xi_mean": xm, "xi_sd": 0.05})
        tails[key] = post(idata_s)
        q6[label] = {s: [float(v) for v in summ(return_level(tails[key], 100)[:, i])]
                     for i, s in enumerate(stations)}
    q6["baseline"] = {s: [float(lo[i]), float(med[i]), float(hi[i])] for i, s in enumerate(stations)}
    R["q6_tail_prior"] = q6

    (OUT / "results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
    idata.to_netcdf(OUT / "fit.nc")
    figures(df, d, stations, nm, R)
    export_web(df, stations, R, {"main": d, "pre2023": dp, **tails}, st_pre)
    print(json.dumps(R["diagnostics"]))


# ------------------------------------------------------- data for the web page
POOL_STATION, POOL_N = "30336", [3, 5, 8, 12, 18]


def export_web(df, stations, R, fits, st_pre, n_draws=300):
    """results/web.json: thinned posterior draws, so the page can answer every
    what-if question live in the browser."""
    keep = np.random.default_rng(SEED).choice(len(fits["main"]["mu0"]), n_draws, replace=False)

    def pack(d, st):
        # one entry per station in `stations` order; null where a fit lacks that station
        return {k: [np.round(v[keep, st.index(s)], 4).tolist() if s in st else None for s in stations]
                for k, v in d.items()}

    raw = pd.read_csv(ROOT / "data" / "season_events_raw.csv", dtype={"station": str})
    meta = pd.read_csv(ROOT / "data" / "stations.csv", dtype={"station": str}).set_index("station")
    full = pd.read_csv(ROOT / "data" / "annual_maxima.csv", dtype={"station": str})
    rejected = []
    for _, r in full[full.reason.str.startswith("unusual", na=False)].iterrows():
        e = raw[(raw.station == r.station) & (raw.season == r.season)].iloc[0]
        rejected += [dict(station=r.station, season=int(r.season), v=float(e[f"v{k}"]), t=str(e[f"t{k}"]))
                     for k in range(1, int(r.rank_used))]

    # Pooling demo: pretend the Copenhagen gauge is new and has only its last N seasons
    pool = {"station": POOL_STATION, "name": meta.name[POOL_STATION], "N": POOL_N, "pooled": {}, "alone": {}}
    for n in POOL_N:
        cut = df[df.station == POOL_STATION].nlargest(n, "season")
        for kind, data in [("pooled", pd.concat([df[df.station != POOL_STATION], cut])), ("alone", cut)]:
            idata_n, st_n = fit(data, draws=500, tune=1000)
            dn = post(idata_n)
            i = st_n.index(POOL_STATION)
            sub = np.random.default_rng(SEED).choice(len(dn["mu0"]), n_draws, replace=False)
            pool[kind][n] = {k: np.round(v[sub, i], 4).tolist() for k, v in dn.items()}
        pool.setdefault("obs", {})[n] = cut.sort_values("season")[["season", "max_cm"]].to_numpy().tolist()

    W = {"now": NOW, "ref": REF, "priors": {k: float(v) for k, v in PRIORS.items()},
         "diagnostics": R["diagnostics"], "n_obs": R["n_obs"], "seasons": R["seasons"],
         "stations": [dict(id=s, name=meta.name[s], coast=meta.coast[s], lat=float(meta.lat[s]), lon=float(meta.lon[s]),
                           obs=df[df.station == s].sort_values("season")[["season", "max_cm"]].to_numpy().tolist())
                      for s in stations],
         "rejected": rejected,
         "oct2023": [{k: r[k] for k in ["station", "level", "time", "record_before"]} for r in R["q4_oct2023"]],
         "draws": {k: pack(v, st_pre if k == "pre2023" else stations) for k, v in fits.items()},
         "pool": pool}
    (OUT / "web.json").write_text(json.dumps(W, separators=(",", ":"), ensure_ascii=False))


# ------------------------------------------------------------------ figures
def figures(df, d, stations, nm, R):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    ink, accent, soft = "#1f2a44", "#c8553d", "#8fa3bf"

    # 1. 100-year level per harbour with interval, and the observed record
    order = np.argsort([r["rl100"][1] for r in R["q1_return_levels"]])
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for k, i in enumerate(order):
        r = R["q1_return_levels"][i]
        ax.plot(r["rl100"][::2], [k, k], color=soft, lw=6, solid_capstyle="round")
        ax.plot(r["rl100"][1], k, "o", color=ink)
        ax.plot(r["record"], k, "|", color=accent, ms=14, mew=2)
    ax.set_yticks(range(len(order)), [R["q1_return_levels"][i]["name"] for i in order])
    ax.set_xlabel("Water level, cm above DVR90")
    ax.set_title("100-year water level in 2026: median and 90% interval\n(red tick: highest level on record)", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "return_levels.png", dpi=150)
    plt.close(fig)

    # 2. return-level curve for two contrasting harbours, today and with +20 cm
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=False)
    T = np.logspace(np.log10(1.5), np.log10(500), 60)
    for ax, s in zip(axes, ["25149", "31573"]):
        if s not in stations:
            continue
        i = stations.index(s)
        di = {k: v[:, i] for k, v in d.items()}
        for shift, col, lab in [(0, ink, "2026"), (20, accent, "2026 + 20 cm sea level")]:
            q = np.array([summ(return_level(di, t, shift=shift)) for t in T])
            ax.fill_between(T, q[:, 0], q[:, 2], color=col, alpha=0.15, lw=0)
            ax.plot(T, q[:, 1], color=col, label=lab)
        obs = np.sort(df[df.station == s].max_cm.to_numpy())
        n = len(obs)
        ax.plot((n + 1) / (n - np.arange(n)), obs, ".", color="grey", label="observed seasons")
        ax.set_xscale("log")
        ax.set_title(nm[i], loc="left")
        ax.set_xlabel("Return period, years")
    axes[0].set_ylabel("cm above DVR90")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "return_curves.png", dpi=150)
    plt.close(fig)

    # 3. October 2023: return period before vs after the event
    q4 = R["q4_oct2023"]
    if q4:
        fig, ax = plt.subplots(figsize=(7, 3))
        for k, r in enumerate(q4):
            for v, col, dy, lab in [(r["T_before"], soft, 0.15, "fitted on data up to 2022/23"),
                                    (r["T_after"], accent, -0.15, "fitted including 2023")]:
                ax.plot([v[0], v[2]], [k + dy] * 2, color=col, lw=5, solid_capstyle="round", label=lab if k == 0 else None)
                ax.plot(v[1], k + dy, "o", color=ink, ms=4)
        ax.set_xscale("log")
        ax.set_yticks(range(len(q4)), [f'{r["name"]} ({r["level"]:.0f} cm)' for r in q4])
        ax.set_xlabel("Return period of the October 2023 water level, years (90% interval)")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(FIG / "oct2023.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
