"""Turn the raw per-season storm events (data/season_events_raw.csv) into the modelling
table data/annual_maxima.csv, applying two transparent quality rules:

1. Completeness: a season is used only if it has at least 75% of the expected
   measurements (15-minute values before 2001/02, 10-minute values after).
2. Neighbour confirmation of unusual values: storm surges are regional. A season maximum
   that is unusually high for that gauge (above its median season maximum + 1.5 x IQR, a Tukey fence) is
   accepted only if a gauge within 200 km has one of its own three biggest storms of that
   season within 36 hours. Otherwise the second, then the third biggest event is tried;
   if none passes, the season is dropped. This removes sensor faults that look like a
   smooth "storm" at one gauge only, without needing a neighbour for ordinary seasons.

Every decision is written to the output with a reason, so a person can overrule it.
"""
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(__file__).parent / "data"
raw = pd.read_csv(D / "season_events_raw.csv", dtype={"station": str})
st = pd.read_csv(D / "stations.csv", dtype={"station": str}).set_index("station")
raw = raw[raw.station.isin(st.index)]  # drops the retired Copenhagen gauge 30337 (only 1999)

ev = []
for k in (1, 2, 3):
    e = raw[["station", "season", f"v{k}", f"t{k}"]].dropna().rename(columns={f"v{k}": "v", f"t{k}": "t"})
    e["time"] = pd.to_datetime(e.t, format="%y%m%dT%H")
    e["rank"] = k
    ev.append(e)
ev = pd.concat(ev)

lat, lon = np.radians(st.lat), np.radians(st.lon)
def km(a, b):
    d = np.sin((lat[a] - lat[b]) / 2) ** 2 + np.cos(lat[a]) * np.cos(lat[b]) * np.sin((lon[a] - lon[b]) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(d))
neigh = {a: [b for b in st.index if b != a and km(a, b) <= 200] for a in st.index}

v1 = raw.groupby("station").v1
limit = v1.median() + 1.5 * (v1.quantile(0.75) - v1.quantile(0.25))

rows = []
for _, r in raw.iterrows():
    expected = 35040 if r.season <= 2000 else 52560
    out = dict(station=r.station, name=st.name[r.station], coast=st.coast[r.station], season=int(r.season),
               n_obs=int(r.n), completeness=round(r.n / expected, 3), max_cm=np.nan, t="", rank_used=0, keep=False, reason="")
    if r.n < 0.75 * expected:
        out["reason"] = "incomplete season"
        rows.append(out); continue
    others = ev[(ev.season == r.season) & ev.station.isin(neigh[r.station])]
    for k in (1, 2, 3):
        v, t = r[f"v{k}"], r[f"t{k}"]
        if pd.isna(v):
            break
        tt = pd.to_datetime(t, format="%y%m%dT%H")
        if v <= limit[r.station] or (abs(others.time - tt) <= pd.Timedelta(hours=36)).any():
            out.update(max_cm=float(v), t=tt.isoformat(), rank_used=k, keep=True,
                       reason="" if k == 1 else f"unusual value(s) not seen at any neighbour gauge: {', '.join(str(int(r[f'v{j}'])) for j in range(1, k))} cm")
            break
    else:
        out["reason"] = "no plausible event: all candidates unusual and unconfirmed"
    rows.append(out)

df = pd.DataFrame(rows)
df.to_csv(D / "annual_maxima.csv", index=False)
print(df.keep.sum(), "kept of", len(df))
print(limit.round(0).to_dict())
print(df[df.reason != ""][["name", "season", "max_cm", "reason"]].to_string(index=False))
