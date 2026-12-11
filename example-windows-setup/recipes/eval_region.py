#!/usr/bin/env python3
"""Plot-only evaluation of the region-by-region GLOBAL model.

Pulls the global model + its FROZEN training options from the bucket, then for a few
longitude strips spanning different ocean basins saves observed-vs-gapfilled graphs
across the year, to eyeball whether ONE global model produces coherent, artifact-free
fills across regimes. A WHOLE-globe gap-fill graph would rebuild the whole-globe
channel cube (the host-OOM the region-by-region design avoids), so evaluation goes
strip by strip, reusing the exact frozen standardization / channels / tile the model
trained with (loaded from options.json -- no re-seeding).

No training -- it loads the checkpoint -- so it is cheap and runs on CPU (inference
only, so no cuDNN concerns).
"""
from pathlib import Path
import json
import os
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")  # headless VM
import matplotlib.pyplot as plt
import pandas as pd

import earthaccess
import mindthegap as mtg
from mindthegap.options import Options
import keras

from region_config import REGIONS, TIME_SLICE

STRIPS = [0, 3, 6]     # span the globe: lon -180..-135 (Pacific), -45..0 (Atlantic), 45..90 (Indian/Arabian Sea)
DATE_FRACS = [0.15, 0.5, 0.85]  # three days spread across the year, per strip
BUCKET = os.environ.get("HF_BUCKET", "")
OUTDIR = Path("outputs")
OUTDIR.mkdir(parents=True, exist_ok=True)
CKPT = OUTDIR / "pace_global_region.keras"
OPTS = OUTDIR / "pace_global_region.options.json"

# Pull the global model + its frozen training options from the bucket.
for name in (CKPT.name, OPTS.name):
    subprocess.run(
        ["hf", "buckets", "cp", f"{BUCKET}/outputs/{name}", str(OUTDIR / name)],
        check=True,
    )
options = Options.from_dict(json.loads(OPTS.read_text()))  # EXACT training config (stats/channels/tile/split)
model = keras.models.load_model(str(CKPT), compile=False)  # inference only -- masked loss not needed
print("loaded global model + frozen options from bucket")

for si in STRIPS:
    box = REGIONS[si]
    print(f"=== strip {si + 1}/8: lon {box[2]:.0f}..{box[3]:.0f} ===")
    earthaccess.login(strategy="environment")  # fresh S3 token per strip
    ds, *_ = mtg.demo_data("pace", region=box, time_slice=slice(*TIME_SLICE))
    ds = mtg.cache_locally(
        ds.chunk({"time": 1, "lat": -1, "lon": -1}),
        path="eval_strip.zarr", overwrite=True,
    )
    ds_gap = mtg.prepare_model_data(ds, options, mode="gapfill")  # reuse frozen stats, relabel real gaps

    avail = pd.to_datetime(ds_gap.time.values)
    mid = avail[4:-4]  # skip the lag-edge days (n_temporal_lags has no full window there)
    picks = [str(mid[int(round(f * (len(mid) - 1)))].date()) for f in DATE_FRACS]
    for d in dict.fromkeys(picks):  # de-dup while keeping order
        try:
            gapfilled = mtg.gapfill_std(ds_gap, model, options, time=d)
            pred = gapfilled["gapfilled_target"].isel(time=0)
            obs = ds_gap["observed_target"].sel(time=d)
            land = ds_gap["land_flag"].sel(time=d)
            obs = obs.where(land == 0)
            pred = pred.where(land == 0)
            lo = float(min(float(obs.min()), float(pred.min())))
            hi = float(max(float(obs.max()), float(pred.max())))
            fig, axes = plt.subplots(1, 2, figsize=(9, 10), sharey=True)
            obs.plot(ax=axes[0], vmin=lo, vmax=hi)
            axes[0].set_title(f"Observed (std): strip {si + 1}, {d}")
            pred.plot(ax=axes[1], vmin=lo, vmax=hi)
            axes[1].set_title(f"Gap-filled: strip {si + 1}, {d}")
            fig.savefig(OUTDIR / f"eval_strip{si + 1}_{d}.png", dpi=140, bbox_inches="tight")
            plt.close(fig)
            print("saved:", f"eval_strip{si + 1}_{d}.png")
        except Exception as exc:
            print(f"skipped strip {si + 1} {d}: {exc}")
    shutil.rmtree("eval_strip.zarr", ignore_errors=True)

print("done: per-strip gap-fill graphs under outputs/ (synced to the bucket)")
