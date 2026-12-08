"""Self-check: the model recovers known parameters from simulated storm maxima."""
import numpy as np, pandas as pd
from scipy.stats import genextreme
import model

rng = np.random.default_rng(1)
true = {"A": (200, 30, 0.05, 0.3), "B": (120, 20, -0.05, 0.3), "C": (150, 25, 0.0, 0.3)}
rows = []
for s, (mu, sig, xi, tr) in true.items():
    for y in range(1990, 2025):
        x = genextreme.rvs(-xi, loc=mu + tr * (y - model.REF), scale=sig, random_state=rng)  # scipy's c = -xi
        rows.append(dict(station=s, season=y, max_cm=x))
df = pd.DataFrame(rows)
idata, st = model.fit(df, draws=500, tune=500)
d = model.post(idata)
for i, s in enumerate(st):
    mu, sig, xi, _ = true[s]
    m = np.median(d["mu0"][:, i]); g = np.median(d["sigma"][:, i])
    print(s, round(m, 1), mu, round(g, 1), sig)
    assert abs(m - mu) < 15 and abs(g - sig) < 10
# return level formula against scipy
di = {k: v[:1, :1] for k, v in d.items()}
rl = model.return_level(di, 100, season=model.REF)[0, 0]
ref = genextreme.ppf(0.99, -di["xi"][0, 0], loc=di["mu0"][0, 0], scale=di["sigma"][0, 0])
assert abs(rl - ref) < 1e-6, (rl, ref)
assert abs(model.p_exceed(di, rl, season=model.REF)[0, 0] - 0.01) < 1e-9
print("ok")

# Sensor-fault filter: a smooth storm peak is kept, a 500 cm jump-in plateau is not
import fetch_dmi
t = np.arange(0, 10 * 86400, 600.0)
level = 60 * np.sin(2 * np.pi * t / 44700) + 150 * np.exp(-((t - 3e5) / 2e4) ** 2)
level[(t > 6e5) & (t < 6.3e5)] = 800  # fault block
ev = fetch_dmi.events(list(zip(t, np.round(level))))
assert ev and abs(ev[0][0] - 3e5) < 6 * 3600 and all(v < 400 for _, v in ev), ev
print("filter ok")
