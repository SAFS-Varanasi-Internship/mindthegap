"""Shared config for the region-by-region global PACE run.

Intentionally free of heavy imports (no TF / mindthegap) so the orchestrator can
import it without pulling TensorFlow into the long-lived parent process.
"""
FULL_BOX = [-70.0, 70.0, -180.0, 180.0]          # global ocean band [lat_min,lat_max,lon_min,lon_max]
N_LON_STRIPS = 8                                  # tile the globe into 8 longitude strips
TIME_SLICE = ("2024-03-01", "2025-03-01")         # one year (built into slice() where used)
N_TEMPORAL_LAGS = 4                               # 4 prev + 4 next days (~8-day composite window)
PASSES = 8                                        # sweeps of all strips (each pass = one epoch per strip)

# The 8 longitude strips spanning the global band (all identical in shape).
_lon = [FULL_BOX[2] + i * (FULL_BOX[3] - FULL_BOX[2]) / N_LON_STRIPS for i in range(N_LON_STRIPS + 1)]
REGIONS = [[FULL_BOX[0], FULL_BOX[1], _lon[i], _lon[i + 1]] for i in range(N_LON_STRIPS)]
