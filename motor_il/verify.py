"""Verify the bundled demo and benchmark using only the Python standard library."""
import hashlib
import json
from pathlib import Path

from motor_il.disturbance_report import CHECKPOINTS


ROOT = Path(__file__).resolve().parents[1]


def verify(root=ROOT):
    assets = root / "artifacts"
    results = json.loads((assets / "disturbance_results.json").read_text())["holdout"]
    for label, filename in CHECKPOINTS.items():
        digest = hashlib.sha256((assets / filename).read_bytes()).hexdigest()
        lateral, mixed = (results[label][key] for key in ("lateral", "mixed"))
        if digest != lateral["sha256"] or digest != mixed["sha256"]:
            raise ValueError(f"{filename} differs from the evaluated checkpoint")
        trials = lateral["trials"]
        conditions = {(t["after_gate"], t["delta_v_m_s"]) for t in trials}
        if len(trials) != 12 or conditions != {(g,v) for g in range(1,7) for v in (.1,.2)}:
            raise ValueError(f"Incomplete lateral coverage for {label}")
        cases = mixed["cases"]
        if set(cases) != {"lateral","vertical","angular","gust","multiple"}:
            raise ValueError(f"Incomplete mixed coverage for {label}")
        if (lateral["baseline"]["episodes"] != 200 or
                any(t["episodes"]+t["skipped"] != 200 for t in trials) or
                any(t["assigned"] != 200 for t in cases.values())):
            raise ValueError(f"Unexpected sample count for {label}")
        print(f"{label:12}  {sum(t['completed'] for t in cases.values())}/1000 mixed laps")
    page = (assets / "four.html").read_text(encoding="utf-8")
    data, _ = json.JSONDecoder().raw_decode(page.split("const data=",1)[1])
    if len(data["flights"]) != 5 or len(data["gates"]) != 7:
        raise ValueError("Incomplete replay")
    for f in data["flights"]:
        times = f["gate_s"]
        if (not f["success"] or f["flags"] or len(f["samples"]) != f["ticks"]+1 or
                len(times) != 7 or not all(a < b for a,b in zip([0]+times,times))):
            raise ValueError("Invalid replay trajectory")
    template = (root / "motor_ppo/four.html").read_text(encoding="utf-8")
    if page != template.replace("/*DATA*/null",json.dumps(data,separators=(",",":"),allow_nan=False)):
        raise ValueError("Replay does not match the viewer template")
    print("Verified four checkpoint hashes, benchmark coverage and five recorded flights.")
    return data


if __name__ == "__main__":
    verify()
