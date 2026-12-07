# Shift-Robust Hierarchical Conditional Conformal Calibration for Demand Forecasting

Now this work builds **reliable prediction intervals** for short-term demand
forecasting. A normal 90% interval is supposed to contain the true value 90%
of the time, but we show that standard methods quietly fail in hard conditions
(hot weather, season changes, certain hours and zones). We propose a method
that fixes this, and we test it on two real datasets.

## What data we used (external sources)

- **Water demand (main dataset):** the public **BWDF** (Battle of Water Demand
  Forecasting) data — 10 district metered areas (DMAs), hourly inflow and
  weather. It is loaded automatically through the public `wf4bwdf` Python package.
- **Electricity load (second dataset, for generality):** the public
  **GEFCom2012** load-forecasting data — 20 zones, hourly load and temperature.
  It comes as three CSV files (`Load_history.csv`, `temperature_history.csv`,
  `Holiday_list.csv`).

## How we ran everything

All code was run in **Google Colab** using Python. The process has two stages:

1. **Forecasts first.** We train an **XGBoost** model with a rolling (weekly)
   origin, re-training as time moves forward, and save the forecasts to a
   `.npz` file (`fc_main.npz` for water, `fc_gef.npz` for electricity). This is
   the slow step and is done only once.
2. **Calibration on top.** The other scripts load those saved forecasts and
   apply the conformal calibration (our method and the baselines), then print
   the coverage results and show the plots.

So the order is always: build the forecast `.npz`, then run the diagnostic /
method / significance scripts on it.

## What results we got

**Water (BWDF):**
- Failing cells (coverage below 0.85 across zone × hour × season): **19% → 3%**
- Whole-day coverage (all 24 hours covered together): **32% → 90%**
- Every season now at or above **0.90**

**Electricity (GEFCom2012) — shows the method is general:**
- Failing cells: **17.8% → 1.4%**
- Whole-day coverage: **47% → 92%**

**Statistical significance (water):** tested with the Wilcoxon signed-rank test
and block-bootstrap confidence intervals over ~77 weekly origins. The
improvements are significant (p < 1e-5), and the whole-day improvement has
p ≈ 1e-14.

## Why these results are good

- Standard conformal bands and simple fixes (recency weighting, ACI) could
  **not** keep 90% coverage in hot or changing weather, or across fine groups.
  Our method restores coverage **everywhere**, while keeping the overall
  (marginal) coverage on target.
- We checked honestly that the gain is **real, not just wider intervals**: at
  the same overall coverage and the same interval width, our method still has
  far fewer failing groups.
- The improvements are **statistically significant**, and they hold on a
  **second, different dataset** (electricity) — so the method is not specific
  to water.

Note: exact conditional coverage is not possible in a fully distribution-free
way, so we report conditional coverage as a validated, significant
**improvement**, with the overall coverage staying at the 90% target.

## Which script does which experiment

(Only the `.py` and `.npz` files are listed here — not the result and plot files.)

| File | What it does |
|------|--------------|
| `HIERARCHICAL CONDITIONAL.py` | The core method: hierarchical conditional conformal (zone → hour → block) with recency weighting. |
| `Final diagnostic shift.py` | Water diagnostics: coverage by season, temperature band, whole-day, and per-cell failures. |
| `Final method.py` | Final water method with temperature weighting, full comparison to baselines, and sensitivity tests. |
| `Significance.py` | Statistical tests (Wilcoxon + block-bootstrap) proving the water improvements are significant. |
| `gef loader.py` | Loads and prepares the GEFCom2012 electricity data (load and temperature). |
| `gef_make_fc.py` | Builds the XGBoost rolling forecasts for the 20 electricity zones. |
| `Electricity_gef.py` | Runs the diagnostics, method, and validity check on the electricity data. |
| `fc.main.npz` | Saved water XGBoost forecasts, used as input by the water scripts. |
