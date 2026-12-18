"""Fit a smoother four-motor demonstration when the racing solution chatters."""
import json
from pathlib import Path
import casadi as ca
import numpy as np
from motor_ppo.optimal_control import nominal, transition, scaled, retime, reconstruct, rollout
from motor_ppo.free_time import problem
from motor_il.tvlqr import linearize, riccati


def main():
    plan, replay = nominal()
    plan.o = dict(plan.o, velocity_limit=2.82, tilt_limit_deg=52.)
    plan.q = dict(plan.q, collective_thrust_max=.365)
    plan.radius += .018
    step = transition(plan)
    root = Path("outputs/tvlqr")
    data = np.load(root/"tracking.npz")
    t = json.loads((root/"tracking.json").read_text())["replay"]["gate_s"]
    x0,u0,t0 = retime(data["states"],data["commands"],t,450/len(data["commands"]))
    op,x,a,times = problem(plan,step,x0,u0,t0)
    op.minimize(2*times[-1]+ca.sumsqr(a[:,1:]-a[:,:-1])
                +.01*ca.sumsqr(x[:3,:]-scaled(x0)[:3,:]))
    op.solver("ipopt",{"print_time":False},dict(max_iter=100,hessian_approximation="limited-memory",
              mu_strategy="adaptive",tol=1e-5,print_frequency_iter=10))
    sol=op.solve_limited()
    tape=reconstruct(plan,step,sol.value(x),sol.value(a),u0)
    report,x,u=rollout(replay,tape)
    if not report["success"]:
        raise RuntimeError("Smooth solution failed replay")
    ref,demand,A,B=linearize(replay,x,u)
    gains=riccati(A,B,position=10000.,velocity=200.,attitude=500.,effort=8.)
    print("Motor delta RMS",np.sqrt(np.mean(np.diff(u,axis=0)**2)))
    np.savez_compressed(root/"smooth.npz",reference=ref,demand=demand,gains=gains)
    (root/"smooth.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
