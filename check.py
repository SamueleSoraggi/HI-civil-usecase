"""Out-of-sample check: fit on storm seasons up to 2014/15, then ask how often the
next ten seasons (2015/16-2024/25) beat the predicted 2-, 10- and 50-year levels.
A well-calibrated model is beaten about 50%, 10% and 2% of the time.

Also recomputes the headline numbers in results/results.json from the saved fit with
scipy, independently of the PyMC code.

Run after model.py: python check.py
"""
import json
from pathlib import Path

import arviz as az
import numpy as np
from scipy.stats import genextreme, binomtest

import model

ROOT = Path(__file__).parent
df = model.load()
train, test = df[df.season <= 2014], df[df.season >= 2015]
idata, st = model.fit(train)
d = model.post(idata)

out = {"n_test": int(len(test))}
for T in [2, 10, 50]:
    hits = 0
    for _, r in test.iterrows():
        i = st.index(r.station)
        # posterior predictive probability of exceeding, averaged over parameter uncertainty
        p = model.p_exceed({k: v[:, i] for k, v in d.items()}, r.max_cm, season=r.season).mean()
        hits += p < 1 / T
    out[f"beaten_{T}y"] = dict(observed=int(hits), expected=round(len(test) / T, 1),
                               p_value=round(binomtest(int(hits), len(test), 1 / T).pvalue, 3))

# Independent recomputation of Q1 with scipy from the saved posterior
R = json.loads((ROOT / "results" / "results.json").read_text())
post = az.extract(az.from_netcdf(ROOT / "results" / "fit.nc"))
stations = list(post.station.values)
worst = 0.0
for r in R["q1_return_levels"]:
    i = stations.index(r["station"])
    mu = post.mu0.values[i] + post.trend.values[i] * (model.NOW - model.REF)
    rl = genextreme.ppf(0.99, -post.xi.values[i], loc=mu, scale=post.sigma.values[i])  # scipy's c = -xi
    worst = max(worst, abs(np.median(rl) - r["rl100"][1]))
out["q1_recomputed_max_abs_diff_cm"] = round(float(worst), 3)
assert worst < 0.5, worst

(ROOT / "results" / "check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
