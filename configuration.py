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
    if q["collective_thrust_max"] <= 0 or any(x <= 0 for x in q["body_rate_max"]):
        raise ValueError("Thrust and body-rate limits must be positive and consistent")
    if o["velocity_limit"] is not None and o["velocity_limit"] <= 0:
        raise ValueError("Velocity limit must be positive or null")
    if not 0 < o["tilt_limit_deg"] < 90:
        raise ValueError("Tilt must be between zero and 90 degrees")
    if min(o["min_crossing_speed"], o["post_finish_max_time"], o["velocity_limit"]) <= 0:
        raise ValueError("Speed limits and finish horizon must be positive")
    if o["post_finish_extra_clearance"] < 0:
        raise ValueError("Finish clearance must be nonnegative")
    if len(e["gates"]) != len(e["gate_order"]) or len(set(e["gate_order"])) != len(e["gates"]):
        raise ValueError("Gate order must name each gate exactly once")
    for gate in e["gates"]:
        if min(gate["width"], gate["height"]) <= 2 * radius:
            raise ValueError("Effective drone diameter does not fit through a gate")
    return copy.deepcopy(config)
