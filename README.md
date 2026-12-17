# How high can the water get? Civil-preparedness use case

A **Human Intelligence** use case: Bayesian storm-surge analysis for 14 Danish harbours on DMI's open tide-gauge data, with an interactive page where every "what if" answer is recomputed live in the browser.

Barriers, pumps, sandbags and standby crews are sized for floods that come once in decades. This project gives those decisions **probabilities with honest ranges**, writes every expert assumption down as an adjustable prior, and lets a planner change the scenario and see the consequence.

## Headline results (2026)

- **100-year water level** with a 90% range for each harbour, e.g. Esbjerg 374 cm (348–411), Copenhagen 185 cm (167–215), Rødbyhavn 197 cm (178–224).
- **+20 cm of sea level** makes today's 100-year flood about **4× as frequent** (a 20–43-year event; most harbours about 25).
- **New record by 2036:** more likely than not in Hirtshals, Frederikshavn, Esbjerg and Bornholm; about 1 in 4 in Copenhagen.
- **October 2023 Baltic storm:** the day before it hit, the model already rated Rødbyhavn's level as about a **1-in-60-year** event (range 17–510 years). Rare, not impossible. Learning from it raised the 100-year level by about 7 cm.
- **Calibrated out of sample:** fitted on seasons up to 2014/15, the predicted 2-, 10- and 50-year levels were beaten 67, 12 and 2 times in the next 134 station-seasons (expected 67, 13.4 and 2.7).

## The interactive page

`report.qmd` renders to one interactive web page (Quarto + Observable JS). A yellow bar that stays visible while scrolling holds **your harbour** and **an extra sea-level scenario**; every chart and answer follows them. Everything is computed in the browser from 300 posterior draws (`results/web.json`).

**How the model is explained:**
- a diagram of the three ingredients: human knowledge, data, model;
- *The anatomy of a storm season*: sliders for typical level, spread and tail shape, showing the 10-year and 100-year levels and the physical ceiling;
- the expert priors in plain language (land uplift, physical limits, related harbours);
- *Partial pooling at work*: pretend Copenhagen has only 3–18 seasons of data and compare "its own data alone" with "borrowing from 13 harbours";
- *A human in the loop*: the sensor faults removed (886 cm on Bornholm, 832 cm at Esbjerg…) and the rules used;
- the out-of-sample calibration check, and a collapsed box with the full maths.

**Six what-if questions, each with its own controls:**

| Question | Controls | What updates |
|---|---|---|
| How high is the flood we must plan for? | Return period (10–1,000 years) | Return-level curve with measured seasons; height and 90% range, today and with the scenario |
| What if the sea rises? | Today's flood; sea-level rise (0–100 cm) | How often today's flood returns; map of all 14 harbours |
| Is our protection high enough? | Protection height; years it must stay dry | Chance of overtopping; height needed for 10% and 1% risk, and "95% sure" |
| Is "the worst we've seen" safe? | Horizon (1–30 years) | Chance of a new record at every harbour |
| What does one storm teach us? | Harbour; before / after October 2023 | Return period of the 2023 level before and after, and the 100-year level |
| What if experts disagree about the worst case? | Lighter / data-driven / heavier tail | 100-year and 1,000-year levels under each view |

## Contents

```
data/
  stations.csv              14 DMI tide gauges used
  season_events_raw.csv     3 biggest storm peaks per gauge and season (from DMI)
  annual_maxima.csv         modelling table, with every exclusion and its reason
  README.md                 source, licence and the quality rules
fetch_dmi.py                download from DMI and extract storm peaks (sensor-fault filter)
build_data.py               completeness + neighbour-confirmation rules -> annual_maxima.csv
model.py                    hierarchical Bayesian GEV model, what-if results, web export
check.py                    out-of-sample calibration and an independent scipy recomputation
tests.py                    model recovers known parameters; fault filter works
test_page.py                headless browser test of the interactive page
report.qmd, styles.css      the interactive page
results/                    web.json (page data), results.json, check.json, fit.nc,
                            denmark.json (map outline, static)
figures/                    static charts (for slides or the homepage card)
```

## Run

```bash
pip install -r requirements.txt
python fetch_dmi.py        # optional: re-download from DMI (~1 hour, ~6 GB of JSON)
python build_data.py
python model.py            # ~4 minutes, writes results/
python check.py
python tests.py
quarto preview report.qmd  # the interactive page (needs internet for the chart libraries)
python test_page.py        # optional headless check (pip install playwright; playwright install chromium)
```

To move the page into the HI homepage, copy `report.qmd`, `styles.css`, `results/web.json`, `results/check.json` and `results/denmark.json` into a use-case folder there. The "Let's talk" link points to `../about.qmd`, which exists in the homepage repo.

## Model in one paragraph

Each harbour's storm-season maximum follows a generalised extreme-value distribution whose location drifts with **relative sea-level rise**. Its prior is 3.2 mm/year minus local land uplift (0.6 mm/year at Esbjerg to 2.1 mm/year at Frederikshavn). Spread and tail shape are partially pooled across harbours. The data find a negative tail shape (−0.12): Danish surges have a physical ceiling.

## Data and credits

Sea level: DMI Open Data, Oceanographic Observation API (`sealev_dvr`, cm above DVR90), downloaded 7 Dec 2026. Free to use with attribution to the Danish Meteorological Institute.
Land uplift and sea-level rise rates: Danish National Survey and Cadastre (KMS), SSC2010 conference abstract 108 (2010): GPS + levelling at ten Danish tide gauges, https://meetingorganizer.copernicus.org/SSC2010/SSC2010-108.pdf
Map outline: Natural Earth 1:50m via the `world-atlas` package (public domain), extracted to `results/denmark.json`.


## Licence

Copyright (c) 2026 Samuele Soraggi, Human Intelligence. **All rights reserved**: no reuse without written permission. Third-party data keeps its own licence. See [LICENSE](LICENSE).
