#!/usr/bin/env python3
"""Train the running global model on ONE longitude strip, in a fresh process.

Called once per (strip, pass) by recipes/region_train.py. Running each strip in
its OWN process is the fix for the host-RAM OOM: 64 fits (8 strips x 8 passes) in
a single long-lived process leak TF graph / tf.data / tracing state until the box
OOMs (~27 GB seen after ~5 strips, even though each strip's cache is only ~0.2 GB).
A subprocess frees everything on exit, so memory returns to baseline each strip.

Cross-strip state is carried on DISK, not in memory:
  - the model (weights + Adam optimizer) via outputs/pace_global_region.keras
    (keras.models.load_model(compile=True) restores the optimizer), and
  - the FROZEN global standardization + channel order + tile + split via
    outputs/pace_global_region.options.json (options.to_dict / Options.from_dict,
    the same round-trip save_model_bundle/load_model_bundle use).

The first strip of the run (no options.json yet) SEEDS + freezes the
standardization with mode="train"; every later strip reuses it with mode="test"
(which still punches the synthetic training clouds), so stats are global-frozen,
not recomputed per strip.
"""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless VM

import keras
import earthaccess
import mindthegap as mtg
from mindthegap.model import UNet, make_generator, fit_model
from mindthegap.options import Options

from region_config import REGIONS, TIME_SLICE, N_TEMPORAL_LAGS

OUTDIR = Path("outputs")
CKPT = OUTDIR / "pace_global_region.keras"
OPTS = OUTDIR / "pace_global_region.options.json"
CACHE_PATH = "region_cache.zarr"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strip", type=int, required=True)
    ap.add_argument("--pass", dest="pass_", type=int, required=True)
    args = ap.parse_args()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    box = REGIONS[args.strip]
    print(f"=== pass {args.pass_ + 1}, strip {args.strip + 1}/{len(REGIONS)}: "
          f"lon {box[2]:.0f}..{box[3]:.0f} ===")

    earthaccess.login(strategy="environment")  # fresh S3 token for this strip (expires ~1h)
    ds, target, missing_flag, land_flag = mtg.demo_data(
        "pace", region=box, time_slice=slice(*TIME_SLICE),
    )
    ds = mtg.cache_locally(
        ds.chunk({"time": 1, "lat": -1, "lon": -1}),
        path=CACHE_PATH, overwrite=True,
    )

    seed = not OPTS.exists()  # very first strip of the whole run seeds the frozen stats
    if seed:
        options = mtg.set_up(smoke_test=False)
        options.fit.epochs = 1  # one epoch per strip-fit; the PASSES loop gives the epochs
        options.set_up_data_options(
            ds, target=target, missing_flag=missing_flag, land_flag=land_flag,
            log_target=True, add_geo=True, n_temporal_lags=N_TEMPORAL_LAGS,
        )
        mtg.set_up_train_split_options(ds, options, split_mode="random")
        mtg.set_up_gridder_options(ds, options, apply=True)  # tile sized on this (representative) strip
        ds_std = mtg.prepare_model_data(ds, options, mode="train")  # seed + FREEZE standardization
        model = UNet(
            (None, None, len(options.data.input_names)),
            tile_size=options.gridder.tile_size,
            input_names=options.data.input_names,
        )
        recompile = True
    else:
        options = Options.from_dict(json.loads(OPTS.read_text()))  # frozen stats + channels + tile + split
        options.fit.epochs = 1
        # Load the running model. Prefer compile=True to CARRY the Adam optimizer across
        # strips -- but that must deserialize the custom masked loss, which the package
        # imports lazily inside fit_model, so it is not registered at load time. Import
        # it explicitly first; if the compiled load still fails, fall back to loading
        # weights only and recompiling fresh (the model keeps learning either way -- only
        # optimizer-momentum continuity is lost). Robust to the exact loss-module name.
        try:
            import mindthegap.losses  # noqa: F401  (runs @register_keras_serializable for masked_mse)
        except Exception:
            pass
        try:
            model = keras.models.load_model(CKPT, compile=True)   # weights + optimizer
            recompile = False
        except Exception as exc:
            print(f"compile=True load failed ({type(exc).__name__}: {exc}); "
                  "loading weights only and recompiling")
            model = keras.models.load_model(CKPT, compile=False)  # weights only -> recompile below
            recompile = True
        model.jit_compile = False  # cuDNN + dynamic (None,None) input: keep XLA off
        ds_std = mtg.prepare_model_data(ds, options, mode="test")  # reuse frozen stats, still makes clouds

    train_ds, val_ds, train_steps, val_steps = make_generator(ds_std, options)
    fit_model(
        model, train_ds, options,
        validation_data=val_ds,
        steps_per_epoch=train_steps,
        validation_steps=val_steps,
        recompile=recompile,  # compile once on the very first fit; then keep the optimizer
        callbacks=[],          # no default EarlyStopping across chunked fits
    )

    model.save(CKPT)
    if seed:
        OPTS.write_text(json.dumps(options.to_dict(), indent=2))
        print(f"seeded + froze standardization -> {OPTS}")
    shutil.rmtree(CACHE_PATH, ignore_errors=True)  # fit is done; free the strip cache
    print(f"strip {args.strip + 1} done; saved {CKPT}")


if __name__ == "__main__":
    main()
