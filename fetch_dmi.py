"""Download DMI tide-gauge data and extract the three biggest storms per station and
storm season (1 July - 30 June). Writes data/season_events_raw.csv.

Source: DMI Open Data, Oceanographic Observation API (free, no API key)
https://www.dmi.dk/friedata/dokumentation/apis/oceanographic-observation-and-tidewater-api

The shipped data/season_events_raw.csv was produced on 2026-12-07 with the same logic
run as JavaScript in a browser (identical rules, see below). Downloads ~6 GB of JSON;
takes about an hour.

Rule for a valid storm peak (sensor-fault filter): within +-6 hours of the peak there is
no jump over 30 cm between consecutive values <= 20 min apart, the level varies by at
least 15 cm (a real tide/surge rises and falls), and there are at least 36 values.
Peaks closer than 3 days to a bigger one count as the same storm.
"""
import csv
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://opendataapi.dmi.dk/v2/oceanObs/collections/observation/items"
STATIONS = ["20047", "20101", "21009", "22331", "23293", "25149", "26359", "26457",
            "29393", "30017", "30336", "31573", "31616", "32048"]
H = 3600


def season(station, y):
    r = requests.get(API, params={"stationId": station, "parameterId": "sealev_dvr",
                                  "datetime": f"{y}-07-01T00:00:00Z/{y + 1}-06-30T23:59:59Z",
                                  "limit": 300000}, timeout=300)
    r.raise_for_status()
    v = sorted((datetime.fromisoformat(f["properties"]["observed"].replace("Z", "+00:00")).timestamp(),
                f["properties"]["value"]) for f in r.json()["features"])
    return v


def events(v, n=3):
    out, checked = [], 0
    for i in sorted(range(len(v)), key=lambda i: -v[i][1]):
        if len(out) >= n or checked > 5000:
            break
        checked += 1
        t0 = v[i][0]
        if any(abs(e[0] - t0) < 3 * 24 * H for e in out):
            continue
        win = [w for w in v if abs(w[0] - t0) <= 6 * H]  # shortcut: O(n) scan per candidate, fine for <=5000 candidates
        jump = max((abs(b[1] - a[1]) for a, b in zip(win, win[1:]) if b[0] - a[0] <= 1200), default=0)
        rng = max(w[1] for w in win) - min(w[1] for w in win)
        if jump <= 30 and rng >= 15 and len(win) >= 36:
            out.append(v[i])
    return out


def main():
    path = Path(__file__).parent / "data" / "season_events_raw.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "season", "n", "first", "last", "v1", "t1", "v2", "t2", "v3", "t3"])
        for s in STATIONS:
            for y in range(1989, 2025):
                v = season(s, y)
                if not v:
                    continue
                day = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d")
                row = [s, y, len(v), day(v[0][0]), day(v[-1][0])]
                for t, x in events(v) + [(None, "")] * 3:
                    row += [x, "" if t is None else datetime.fromtimestamp(t, timezone.utc).strftime("%y%m%dT%H")]
                w.writerow(row[:11])
                print(s, y, row[5])


if __name__ == "__main__":
    main()
