#!/usr/bin/env python3
"""Region-by-region GLOBAL PACE gap-fill: orchestrator (TF-free parent).

Tiles the globe into longitude strips and trains ONE running model over all of
them, but runs EACH strip in a fresh subprocess (recipes/train_one_strip.py) so
no TensorFlow state accumulates across the 64 fits. The single-process version of
this loop OOM'd host RAM (~27 GB after ~5 strips) because 8 strips x 8 passes of
model.fit in one process leak graph / tf.data / tracing state; a subprocess frees
all of it on exit, so each strip starts from baseline memory.

This parent imports NO TensorFlow. It only sequences the workers, records the last
completed pass (so a preempted managed job resumes at the right pass), and syncs
outputs/ to the HF bucket after each pass. All the heavy lifting -- caching a
strip, seeding/reusing the frozen global standardization, and carrying the model
(weights + optimizer) and options across strips via disk -- lives in the worker.
"""
import os
import subprocess
import sys
from pathlib import Path

from region_config import REGIONS, PASSES

BUCKET = os.environ.get("HF_BUCKET", "")
OUTDIR = Path("outputs")
PASS_MARKER = OUTDIR / "pace_global_region.pass"
WORKER = Path(__file__).with_name("train_one_strip.py")


def sync_outputs():
    if BUCKET:
        subprocess.run(["hf", "buckets", "sync", "outputs", f"{BUCKET}/outputs"], check=False)


OUTDIR.mkdir(parents=True, exist_ok=True)
start_pass = int(PASS_MARKER.read_text().strip()) if PASS_MARKER.exists() else 0
if start_pass:
    print(f"resuming at pass {start_pass + 1}/{PASSES} (marker found)")

for k in range(start_pass, PASSES):
    for i in range(len(REGIONS)):
        # check=True: a worker crash stops the run (better than silently skipping a strip).
        subprocess.run(
            [sys.executable, str(WORKER), "--strip", str(i), "--pass", str(k)],
            check=True,
        )
    PASS_MARKER.write_text(str(k + 1))
    sync_outputs()  # sync the running model after every full pass (resumable)
    print(f"=== pass {k + 1}/{PASSES} complete (all {len(REGIONS)} strips) ===")

sync_outputs()
print("done: region-by-region GLOBAL training complete (each strip trained in its own process)")
