"""Offline learning figures and physical-time motor/trajectory animation."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def learning_plot(directory):
    directory = Path(directory)
    rows = json.loads((directory/"metrics.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    status=json.loads((directory/"status.json").read_text())
    race=status.get("task")=="race"
    speed=status.get('phase')=='speed'
    specifications = [("episode_return", "Training episode return"), ("eval_success_rate", "Full-lap success" if race else "Validation completion rate"),
                      ("best_lap_s" if speed else "eval_mean_gates" if race else "eval_position_rmse_m", "Best reliable lap [s]" if speed else "Full-start mean gates passed [0–7]" if race else "Validation position RMSE [m]"),
                      ("transitions_per_second", "Training transitions/s (excluding validation)")]
    for ax, (key, title) in zip(axes.flat, specifications):
        points = [(row["steps"], row[key]) for row in rows if row.get(key) is not None and (key != "episode_return" or row.get("episodes", 0) > 0)]
        if points:
            x, y = np.asarray(points).T
            ax.plot(x, y, color="#2479b5", marker="." if "eval" in key else None)
        ax.set(title=title, xlabel="Aggregate environment transitions")
        ax.grid(alpha=.25)
    if speed and status.get('baseline_lap_s'):
        axes.flat[2].axhline(status['baseline_lap_s'],color='.5',ls='--',label='Baseline')
        axes.flat[2].legend()
    fig.suptitle("Nominal motor-thrust PPO — measured training and deterministic validation")
    temporary = directory/"learning_curves.tmp.png"
    fig.savefig(temporary, dpi=140)
    temporary.replace(directory/"learning_curves.png")
    plt.close(fig)


def animate_rollout(directory, filename="best_rollout.json"):
    directory = Path(directory)
    rollout = json.loads((directory/filename).read_text())
    x = np.asarray(rollout["state"])
    times = np.asarray(rollout["time_s"])
    command = np.asarray(rollout["commanded_thrust_N"])
    actual = np.asarray(rollout["actual_thrust_N"])
    fig = plt.figure(figsize=(10, 5), constrained_layout=True)
    ax = fig.add_subplot(121, projection="3d")
    motor = fig.add_subplot(122)
    p = x[:, :3]
    ax.plot(*p.T, color=".8", lw=1, label="Full evaluation trajectory")
    if rollout["task"] == "hover":
        ax.scatter(*rollout["target"], marker="*", s=90, color="green", label="Hover target")
    for gate in rollout["scene"]["gates"]:
        local = np.array([[0, -gate['width']/2, -gate['height']/2], [0, gate['width']/2, -gate['height']/2],
                          [0, gate['width']/2, gate['height']/2], [0, -gate['width']/2, gate['height']/2], [0, -gate['width']/2, -gate['height']/2]])
        world = local@np.array(gate["rotation"]).T+gate["centre"]
        ax.plot(*world.T, color=".4"); ax.text(*gate["centre"], f"G{gate['id']}")
    trace, = ax.plot([], [], [], color="#2479b5", lw=2)
    arms = [ax.plot([], [], [], color="#d76020", lw=3)[0] for _ in range(2)]
    low, high = p.min(axis=0)-.25, p.max(axis=0)+.25
    if rollout["task"] == "race" and rollout["scene"]["gates"]:
        centres=np.array([g["centre"] for g in rollout["scene"]["gates"]])
        low=np.minimum(low,centres.min(axis=0)-.35)
        high=np.maximum(high,centres.max(axis=0)+.35)
    if rollout["task"] == "hover":
        low = np.minimum(low, np.array(rollout["target"])-.3)
        high = np.maximum(high, np.array(rollout["target"])+.3)
    ax.set(xlim=(low[0],high[0]), ylim=(low[1],high[1]), zlim=(max(0.,low[2]),high[2]), xlabel="X [m]", ylabel="Y [m]", zlabel="Z [m]")
    ax.legend(fontsize=7)
    indices = np.arange(4)
    bars = motor.bar(indices-.18, command[0], width=.35, label="Commanded")
    delivered = motor.bar(indices+.18, actual[0], width=.35, label="Delivered")
    motor.set(xticks=indices, xticklabels=rollout["motor_labels"], ylabel="Individual thrust [N]", ylim=(0., .125))
    motor.legend(); motor.grid(axis="y", alpha=.2)
    text = motor.text(.03, .97, "", transform=motor.transAxes, va="top")
    status = "SUCCESS" if rollout["representative_success"] else "NOT SUCCESSFUL"
    fig.suptitle(f"PPO {rollout['task']} evaluation — {status}; checkpoint step {rollout.get('checkpoint_steps', 0):,}")
    # Rendering stays in NumPy: do not compile fresh JAX kernels for every clip shape.
    quat = x[:, 6:10]/np.linalg.norm(x[:, 6:10], axis=-1, keepdims=True)
    qx, qy, qz, qw = quat.T
    matrices = np.stack((1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw),
                         2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw),
                         2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)), axis=-1).reshape(-1,3,3)
    def frame(i):
        trace.set_data_3d(*p[:i+1].T)
        for line, local in zip(arms, (np.array([[-.033,-.033,0],[.033,.033,0]]), np.array([[-.033,.033,0],[.033,-.033,0]]))):
            line.set_data_3d(*(local@matrices[i].T+p[i]).T)
        k = min(i, len(command)-1)
        for bar, value in zip(bars, command[k]): bar.set_height(value)
        for bar, value in zip(delivered, actual[k]): bar.set_height(value)
        gates=(f"\nGates passed {rollout['gates_passed'][i]}/7" if rollout["task"]=="race" else "")
        text.set_text(f"Physical time {times[i]:.2f} s\nEvaluation success {rollout['report']['eval_success_rate']:.0%}"+gates)
        return [trace, text, *arms, *bars, *delivered]
    count = min(160, max(2, round(float(times[-1])*20)+1))
    frames = np.unique(np.linspace(0, len(x)-1, count, dtype=int))
    fps = (len(frames)-1)/max(float(times[-1]), .05)
    animation = FuncAnimation(fig, frame, frames=frames, interval=50)
    temporary=directory/"policy.tmp.gif"
    animation.save(temporary, writer=PillowWriter(fps=fps), dpi=90)
    temporary.replace(directory/"policy.gif")
    plt.close(fig)
