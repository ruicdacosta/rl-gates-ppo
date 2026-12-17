"""Load the three experiment configurations, with paths relative to the project."""
from pathlib import Path
import copy
import yaml

ROOT = Path(__file__).resolve().parent


def load_config(directory=None):
    directory = Path(directory) if directory else ROOT / "config"
    config = {}
    for name in ("quadrotor", "environment", "optimization"):
        with (directory / f"{name}.yaml").open(encoding="utf-8") as stream:
            config[name] = yaml.safe_load(stream)
    config["project_root"] = str(ROOT)
    q, e, o = config["quadrotor"], config["environment"], config["optimization"]
    radius = q["collision_radius"] + o["safety_margin"]
    if radius <= 0 or q["mass"] <= 0 or q["gravity"] <= 0:
        raise ValueError("Mass, gravity and effective collision radius must be positive")
    if q["collision_radius"] <= 0 or o["safety_margin"] < 0:
        raise ValueError("Collision radius must be positive and safety margin nonnegative")
    if q["collective_thrust_max"] <= o["min_thrust"] or any(x <= 0 for x in q["body_rate_max"]):
        raise ValueError("Thrust and body-rate limits must be positive and consistent")
    if o["velocity_limit"] is not None and o["velocity_limit"] <= 0:
        raise ValueError("Velocity limit must be positive or null")
    if o["initial_speed"] <= 0 or o["max_refinements"] < 0 or o["validation_max_samples"] < 100:
        raise ValueError("Invalid initialization, refinement or validation budget setting")
    if o["post_finish_constraint_intervals"] < 2 or o["post_finish_max_time"] <= o["min_duration"]:
        raise ValueError("Invalid post-finish sampling or horizon setting")
    if not 0 < o["tilt_limit_deg"] < 90:
        raise ValueError("The upright attitude reconstruction requires tilt in (0, 90) degrees")
    if min(o["min_duration"], o["min_thrust"], o["min_crossing_speed"],
           o["validation_dt"], o["collision_smoothing"]) <= 0:
        raise ValueError("Numerical lower bounds and sampling settings must be positive")
    if o["constraint_intervals"] < 2:
        raise ValueError("At least two constraint intervals are required")
    if len(e["gates"]) != len(e["gate_order"]) or len(set(e["gate_order"])) != len(e["gates"]):
        raise ValueError("Gate order must name each gate exactly once")
    for gate in e["gates"]:
        if min(gate["width"], gate["height"]) <= 2 * radius:
            raise ValueError("Effective drone diameter does not fit through a gate")
    if "multistart" in o:
        multi = o["multistart"]
        if not multi["first_segment_durations_s"] or any(t < o["initialization_min_duration"] for t in multi["first_segment_durations_s"]):
            raise ValueError("Multi-start durations must be positive and compatible with seed initialization")
        if not 0 <= multi["offset_fraction"] < 1:
            raise ValueError("Multi-start offset_fraction must be in [0,1)")
    return copy.deepcopy(config)
