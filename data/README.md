# Data

| File | What it is |
|---|---|
| `stations.csv` | The 14 DMI tide gauges used, with coast and position |
| `season_events_raw.csv` | For each gauge and storm season (1 July–30 June): number of measurements, first/last day, and the three biggest storm peaks (cm above DVR90, UTC time as `yymmddTHH`) |
| `annual_maxima.csv` | The modelling table: one season maximum per gauge and season, with `keep` and the `reason` for every exclusion or replacement |

## Source and licence

DMI Open Data, *Oceanographic Observation API*, parameter `sealev_dvr` (sea level relative to DVR90, cm), downloaded 7 December 2026 from `https://opendataapi.dmi.dk/v2/oceanObs/`. DMI open data is free to use, including commercially, with attribution to DMI.

Values are DMI's automatically quality-controlled observations. They still contain sensor faults, so we applied the rules below.

## Quality rules

1. **Storm-peak shape** (`fetch_dmi.py`). A peak counts only if the water moves smoothly around it: within ±6 hours, no jump of more than 30 cm between consecutive readings and at least 15 cm of rise and fall. This removed, for example, readings of 832 cm at Esbjerg (Sept 2023), 852 cm at Aarhus (June 2013) and 601 cm at Frederikshavn (Aug 2024).
2. **Completeness** (`build_data.py`). A season is used only with at least 75% of the expected readings.
3. **Neighbour confirmation of unusual values** (`build_data.py`). A season maximum above the gauge's own median + 1.5 × IQR must coincide (±36 h) with one of the three biggest storms at a gauge within 200 km. If not, the next-biggest event is used. Six seasons were affected, all listed in `annual_maxima.csv`. One example is Rødbyhavn showing 236 cm on 18 Dec 2014, when neither Gedser nor any other gauge saw a storm.

These are judgement calls, written down so anyone can disagree. Known borderline values we **kept** because they pass the rules: Hanstholm 181 cm (Jan 2015) and 177 cm (Aug 2022).

The older Copenhagen gauge (30337) stops in 1999 and is not used; Copenhagen is gauge 30336.
