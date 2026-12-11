#!/usr/bin/env python3
"""Plot-only job: load the trained Indo-Pacific model from the HF bucket and save a
full-region gap-fill graph for ONE DAY PER MONTH (12 graphs), then sync to the
bucket. No training -- it loads the checkpoint, so it is cheap and fast (a T4 does
the 12 inferences in minutes). Mirrors train.py's data setup + graph section, with
train_model replaced by a checkpoint load.

Run it whenever you want to re-plot without paying for a training run.
"""
from pathlib import Path
import os
import subprocess

import matplotlib
matplotlib.use("Agg")  # headless VM: no display, just save figures
import matplotlib.pyplot as plt
import pandas as pd

import earthaccess
import mindthegap as mtg
import keras

REGION = [-45.0, 30.0, 20.0, 180.0]              # Indo-Pacific box (same as train.py)
TIME_SLICE = slice("2024-03-01", "2025-03-01")   # one year
N_TEMPORAL_LAGS = 4                              # must match the trained model (18 channels)
BUCKET = os.environ.get("HF_BUCKET", "")

earthaccess.login(strategy="environment")

# Same data setup as train.py so the channels match the trained model. Cache to
# local disk once (inside the ~1h token window) so standardization + gap-fill reads
# never touch S3 (avoids the ExpiredToken crash on longer jobs).
options = mtg.set_up(smoke_test=False)
ds, target, missing_flag, land_flag = mtg.demo_data(
    "pace", region=REGION, time_slice=TIME_SLICE,
)
ds = mtg.cache_locally(
    ds.chunk({"time": 1, "lat": -1, "lon": -1}),
    path="pace_indopac.zarr",
)
ds.attrs["region_name"] = "indo-pacific"
options.set_up_data_options(
    ds,
    target=target,
    missing_flag=missing_flag,
    land_flag=land_flag,
    log_target=True,
    add_geo=True,
    n_temporal_lags=N_TEMPORAL_LAGS,
)
mtg.set_up_train_split_options(ds, options, split_mode="random")
mtg.set_up_gridder_options(ds, options, apply=True)

# Compute + record the standardization stats so gap-fill mode can reuse them (it is
# the first thing train_model does internally). Without it, prepare_model_data(
# mode="gapfill") errors that options.data.standardization is empty. Recomputed from
# the same cached data, so effectively identical to the training run's stats.
mtg.prepare_model_data(ds, options, mode="train")

outdir = Path("outputs")
outdir.mkdir(parents=True, exist_ok=True)

# Load the trained model from the bucket checkpoint (compile=False: inference only,
# so the custom masked loss is not needed).
ckpt = outdir / "pace_checkpoint.keras"
subprocess.run(
    ["hf", "buckets", "cp", f"{BUCKET}/outputs/pace_checkpoint.keras", str(ckpt)],
    check=True,
)
model = keras.models.load_model(str(ckpt), compile=False)
print("loaded trained model from bucket checkpoint")

ds_gap = mtg.prepare_model_data(ds, options, mode="gapfill")

# One day per month across the year: snap each month's 15th to the nearest day that
# actually exists in the record, so all 12 months get a graph even if a mid-month
# day is missing.
avail = pd.to_datetime(ds_gap.time.values)
month_starts = pd.date_range("2024-03-01", "2025-02-01", freq="MS")
check_dates = []
for m in month_starts:
    target_day = m + pd.Timedelta(days=14)  # the 15th
    idx = avail.get_indexer([target_day], method="nearest")[0]
    iso = str(avail[idx].date())
    if iso not in check_dates:
        check_dates.append(iso)
print("months to plot:", check_dates)

for d in check_dates:
    try:
        gapfilled = mtg.gapfill_std(ds_gap, model, options, time=d)
        pred = gapfilled["gapfilled_target"].isel(time=0)
        obs = ds_gap["observed_target"].sel(time=d)
        land = ds_gap["land_flag"].sel(time=d)
        obs = obs.where(land == 0)
        pred = pred.where(land == 0)
        lo = float(min(float(obs.min()), float(pred.min())))
        hi = float(max(float(obs.max()), float(pred.max())))
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        obs.plot(ax=axes[0], vmin=lo, vmax=hi)
        axes[0].set_title(f"Observed (standardized): {d}")
        pred.plot(ax=axes[1], vmin=lo, vmax=hi)
        axes[1].set_title(f"Gap-filled entire region: {d}")
        fig.savefig(outdir / f"gapfill_{d}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        print("saved monthly gap-fill graph:", d)
    except Exception as exc:
        print(f"skipped {d}: {exc}")

print("done: monthly gap-fill graphs under outputs/ (synced to the bucket)")
