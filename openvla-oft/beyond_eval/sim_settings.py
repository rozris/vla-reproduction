"""Editable simulation settings for Beyond-LLM-style virtual-time experiments.

Edit only the UPPERCASE values below to change default experiment settings.
CLI flags in run_benchmark.py override these settings for a particular run.

TIMING SEMANTICS
----------------
* MuJoCo computes the physics, but wall time spent calculating that physics
  NEVER advances robot virtual time in ``virtual_event`` mode.
* VLA compute/pipeline wall time IS replayed as a future virtual completion.
* SENSOR_LATENCY_MS is the time between the *native MuJoCo sensor sample*
  and its availability to the VLA. It defaults to 2 ms because the measured
  LIBERO 50-ms update returned a sample from 2 ms before step completion.
  This is NOT a change to MuJoCo's 2-ms integration timestep. Values below
  the actual sample phase cannot make the observation arrive before the
  completed env.step; the effective latency will be limited by that phase.
* For variable simulated sensor transfer latency, the captured RGB/proprio
  stay the native sampled data; the VLA request is scheduled later. Camera
  optics/exposure/noise and motor dynamics are NOT simulated.
"""

TIMELINE = "virtual_event"
OBSERVATION_MODE = "native_on_request"  # verified Task 0; verify more tasks before paper comparisons
CONTROL_PERIOD_MS = 300.0  # PILOT ONLY; replace with RTT-calibrated period for sweep
SENSOR_LATENCY_MS = 2.0  # virtual sensor sample -> policy-side availability, in ms
EXTRA_TRANSPORT_MS = 0.0  # model return transport, beyond measured local inference pipeline
HOLD_BETWEEN = "hold_target"
HOLD_STALL = "hold_target"
STEP_BUDGET = "control"
WARMUP_INFERENCES = 1  # pilot recommendation; same setting required for RTT calibration
SAVE_VIDEO = False  # native_on_request cannot render a full-frame video every tick
STABILIZE_STEPS = 10

# Horizon policy for virtual_event:
#   extend: allow the full action-control budget (may exceed LIBERO's 1000 ticks).
#   truncate: preserve LIBERO's original horizon and record a failed/truncated episode.
ENV_HORIZON_POLICY = "extend"

PREFETCH_TIMING = "boundary_before_dispatch"
ENV_STEP_MS = 2.0  # native MuJoCo timestep; legacy runners explicitly retain 50 ms
