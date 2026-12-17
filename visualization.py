"""Matplotlib figures and optional simultaneous, physical-time reference animation."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from dynamics import attitude_matrix
from method_registry import METHODS

COLORS = {name: definition["color"] for name, definition in METHODS.items()}
LABELS = {name: definition["label"] for name, definition in METHODS.items()}


def label(name, result):
    suffix = ""
    if result.get("search_statistics") and result["accepted"]:
        suffix = f" (best of {result['search_statistics']['attempts']} starts)"
    if not result["accepted"]:
        suffix = " (unaccepted candidate)"
    return LABELS.get(name, name)+suffix


def _save(fig, directory, name, config):
    directory = Path(directory)/"figures"
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(directory/f"{name}.{suffix}", dpi=config["optimization"]["figure_dpi"], bbox_inches="tight")
    plt.close(fig)


def draw_environment(ax, environment, three_d=True):
    triangles = environment.visual_triangles
    if three_d:
        ax.add_collection3d(Poly3DCollection(triangles, facecolors="#a6a8ab", edgecolors="#66686b",
                                            linewidths=.15, alpha=.24))
        for gate in environment.gates:
            ax.text(*gate.c+[0, 0, .37], f"G{gate.id}", fontsize=8)
        ax.set(xlabel="X [m]", ylabel="Y [m]", zlabel="Z [m]")
        ax.view_init(elev=31, azim=-48)
    else:
        ax.add_collection(PolyCollection(triangles[:, :, :2], facecolors="#bfc1c4", edgecolors="#77797c",
                                         linewidths=.15, alpha=.18))
        for gate in environment.gates:
            ax.annotate(f"G{gate.id}", gate.c[:2], xytext=(5, 6), textcoords="offset points", fontsize=8)
        ax.set(xlabel="X [m]", ylabel="Y [m]", aspect="equal")
    ax.grid(True, alpha=.25)


def _limits(ax, environment, samples, three_d):
    points = np.vstack([environment.visual_triangles.reshape(-1, 3), *[s["position"] for s in samples.values()]])
    low, high = points.min(0)-.15, points.max(0)+.15
    ax.set_xlim(low[0], high[0]); ax.set_ylim(low[1], high[1])
    if three_d:
        ax.set_zlim(min(-.16, low[2]), high[2]+.2)
        ax.set_box_aspect((high[0]-low[0], high[1]-low[1], high[2]+.2-min(-.16, low[2])))


def plot_comparison(results, environment, config, output):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white", "axes.grid": True, "grid.alpha": .25})
    samples = {name: result["trajectory"].sample(max(config["optimization"]["plot_dt"],
               result["trajectory"].lap_time/(config["optimization"].get("export_max_samples", 100000)-1)))
               for name, result in results.items()}
    fig = plt.figure(figsize=(13, 6), constrained_layout=True)
    axes = [fig.add_subplot(121, projection="3d"), fig.add_subplot(122)]
    for index, ax in enumerate(axes):
        three_d = index == 0
        draw_environment(ax, environment, three_d)
        for name, result in results.items():
            p = samples[name]["position"]
            color = COLORS[name]
            ax.plot(*p.T if three_d else p[:, :2].T, color=color, lw=1.8, label=label(name, result))
            crossings = result["trajectory"].control_points[:, :, -1]
            ax.scatter(*crossings.T if three_d else crossings[:, :2].T, color=color, s=19, marker="o")
        p0 = np.asarray(config["environment"]["initial_position"])
        ax.scatter(*p0 if three_d else p0[:2], marker="*", color="green", s=85, label="Start")
        finish = environment.gates[-1].c
        ax.scatter(*finish if three_d else finish[:2], marker="s", facecolors="none", edgecolors="crimson", s=85, label="Final gate")
        _limits(ax, environment, samples, three_d)
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.10), ncol=2, fontsize=8)
    fig.suptitle("CrazyRun optimized reference trajectories — course v2, corrected G7 collision geometry")
    _save(fig, output, "trajectories_comparison", config)

    fig, axes = plt.subplots(4, 3, figsize=(13, 11), sharex=True, constrained_layout=True)
    for name, result in results.items():
        sample, color = samples[name], COLORS[name]
        for row, (key, units) in enumerate((("position", "m"), ("velocity", "m/s"), ("acceleration", "m/s²"))):
            for axis, component in enumerate("XYZ"):
                axes[row, axis].plot(sample["time"], sample[key][:, axis], color=color, label=label(name, result))
                axes[row, axis].set_ylabel(f"{component} {key} [{units}]")
        for column, (key, units) in enumerate((("velocity", "m/s"), ("acceleration", "m/s²"), ("jerk", "m/s³"))):
            axes[3, column].plot(sample["time"], np.linalg.norm(sample[key], axis=1), color=color)
            axes[3, column].set(ylabel=f"{key.capitalize()} magnitude [{units}]", xlabel="Physical time [s]")
        for crossing in result["trajectory"].crossing_times:
            axes[0, 0].axvline(crossing, color=color, lw=.5, alpha=.3)
    vmax = config["optimization"]["velocity_limit"]
    if vmax is not None:
        axes[3, 0].axhline(vmax, color="black", ls="--", label="Planner speed limit")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Translational reference states (physical time; knot sides checked separately)")
    _save(fig, output, "translational_states", config)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, constrained_layout=True)
    for name, result in results.items():
        sample = samples[name]
        for axis, title in enumerate(("Roll", "Pitch", "Yaw", "Tilt")):
            data = sample["rpy"][:, axis] if axis < 3 else sample["tilt"]
            axes.flat[axis].plot(sample["time"], np.rad2deg(data), color=COLORS[name], label=label(name, result))
            axes.flat[axis].set(ylabel=f"{title} [deg]", xlabel="Physical time [s]")
    axes[1, 1].axhline(config["optimization"]["tilt_limit_deg"], ls="--", color="black", label="Assumed tilt limit")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Reconstructed reference attitude — body-to-world ZYX Euler convention")
    _save(fig, output, "attitude_comparison", config)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, constrained_layout=True)
    for name, result in results.items():
        sample = samples[name]
        axes.flat[0].plot(sample["time"], sample["thrust"], color=COLORS[name], label=label(name, result))
        for k in range(3):
            axes.flat[k+1].plot(sample["time"], sample["omega"][:, k], color=COLORS[name])
    axes.flat[0].set_ylabel("Collective thrust [N]")
    axes.flat[0].axhline(config["quadrotor"]["collective_thrust_max"], color="black", ls="--")
    axes.flat[0].axhline(config["optimization"]["min_thrust"], color="black", ls="--")
    for k, title in enumerate(("Roll", "Pitch", "Yaw")):
        axes.flat[k+1].set_ylabel(f"Body {title.lower()} rate [rad/s]")
        for sign in (-1, 1):
            axes.flat[k+1].axhline(sign*config["quadrotor"]["body_rate_max"][k], color="black", ls="--")
    for ax in axes.flat:
        ax.set_xlabel("Physical time [s]")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Reconstructed reference inputs — no closed-loop or individual-motor commands")
    _save(fig, output, "control_inputs_comparison", config)

    columns = 4
    fig, axes = plt.subplots(int(np.ceil(len(environment.gates)/columns)), columns,
                             figsize=(13, 7), squeeze=False, constrained_layout=True)
    radius = config["quadrotor"]["collision_radius"]+config["optimization"]["safety_margin"]
    for i, gate in enumerate(environment.gates):
        ax = axes.flat[i]
        ax.add_patch(Rectangle((-gate.w/2-.05, -gate.h/2-.05), gate.w+.1, gate.h+.1, color=".75"))
        ax.add_patch(Rectangle((-gate.w/2, -gate.h/2), gate.w, gate.h, facecolor="white", edgecolor="black"))
        ax.add_patch(Rectangle((-gate.w/2+radius, -gate.h/2+radius), gate.w-2*radius, gate.h-2*radius,
                               fill=False, ls="--", edgecolor="green", label="Admissible centres"))
        ax.plot(0, 0, "+", color="black", label="Opening centre")
        for name, result in results.items():
            crossing = gate.to_local(result["trajectory"].control_points[i, :, -1])
            ax.scatter(*crossing[1:], color=COLORS[name], s=38, label=label(name, result))
        ax.set(title=f"G{gate.id}", xlabel="Local u [m]", ylabel="Local v [m]", aspect="equal",
               xlim=(-.32, .32), ylim=(-.32, .32))
    for ax in list(axes.flat)[len(environment.gates):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if len(environment.gates) < axes.size:
        axes.flat[-1].legend(handles, labels, loc="center", fontsize=9)
    fig.suptitle("Free optimized crossing positions within the actual gate openings")
    _save(fig, output, "gate_crossing_comparison", config)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    is_multistart = any(result.get("search_statistics") for result in results.values())
    for index, (name, result) in enumerate(results.items()):
        color = COLORS[name]
        title = LABELS[name]+("\nNOT ACCEPTED" if not result["accepted"] else "")
        axes[0].bar(title, result["trajectory"].lap_time, color=color)
        solve_time = (result["search_statistics"]["total_planning_s"] if is_multistart
                      else result["timing"]["solver_s"])
        axes[1].bar(title, solve_time, color=color)
        width = .8/len(results)
        axes[2].bar(np.arange(len(environment.gates))+(index-(len(results)-1)/2)*width, result["trajectory"].durations,
                    width=width*.95, color=color, label=title)
    axes[0].set(ylabel="Lap objective [s]", title="Candidate lap time")
    axes[1].set(ylabel="All search planning [s]" if is_multistart else "IPOPT computation [s]",
                title="All starts, including failures and validation" if is_multistart else "Includes initialization and refinement")
    axes[2].set(xlabel="Segment ending at gate", ylabel="Duration [s]", xticks=np.arange(len(environment.gates)),
                xticklabels=[str(g.id) for g in environment.gates])
    axes[2].legend(fontsize=8)
    if len(results) > 2:
        for ax in axes[:2]:
            ax.tick_params(axis="x", labelsize=7)
            plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    _save(fig, output, "performance_comparison", config)


def animate_comparison(results, environment, config, output):
    o = config["optimization"]
    samples = {name: result["trajectory"].sample(o["plot_dt"]) for name, result in results.items()}
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    draw_environment(ax, environment)
    _limits(ax, environment, samples, True)
    text = ax.text2D(.02, .98, "", transform=ax.transAxes, va="top", fontsize=9)
    artists = {}
    for name, result in results.items():
        trace, = ax.plot([], [], [], color=COLORS[name], lw=1.6, label=label(name, result))
        arms = [ax.plot([], [], [], color=COLORS[name], lw=3)[0] for _ in range(2)]
        finish, = ax.plot([], [], [], marker="x", ms=8, color=COLORS[name], ls="")
        artists[name] = trace, arms, finish
    ax.legend(loc="lower left", fontsize=7)
    fig.suptitle("Optimized references — common physical clock; no closed-loop simulation")
    end = max(r["trajectory"].lap_time for r in results.values())
    times = np.unique(np.r_[np.arange(0, end, o["animation_time_step"]), end])
    if len(times) > o.get("animation_max_frames", 600):
        times = np.linspace(0, end, o.get("animation_max_frames", 600))
    l = config["quadrotor"]["rotor_xy_offset"]
    def frame(t):
        lines = [f"Physical time: {t:.2f} s"]
        for name, result in results.items():
            trajectory = result["trajectory"]
            trace, arms, finish = artists[name]
            now = min(float(t), trajectory.lap_time)
            reference = trajectory.evaluate(now)
            p = reference["position"]
            sample = samples[name]
            trail = np.vstack((sample["position"][sample["time"] <= now], p))
            trace.set_data_3d(*trail.T)
            done = t >= trajectory.lap_time-1e-10
            count = int(np.searchsorted(trajectory.crossing_times, now+1e-10, side="right"))
            if done:
                for arm in arms:
                    arm.set_data_3d([], [], [])
                finish.set_data_3d([p[0]], [p[1]], [p[2]])
            else:
                R = attitude_matrix(reference["rpy"])
                for arm, local in zip(arms, (np.array([[-l, -l, 0], [l, l, 0]]),
                                              np.array([[-l, l, 0], [l, -l, 0]]))):
                    arm.set_data_3d(*(local@R.T+p).T)
            state = f"FINISHED {trajectory.lap_time:.3f} s" if done else f"Gates {count}/{len(environment.gates)}"
            if not result["accepted"]:
                state += " | UNACCEPTED CANDIDATE"
            lines.append(f"{LABELS[name]}: {state}")
        text.set_text("\n".join(lines))
        return [text]
    directory = Path(output)/"animations"
    directory.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(fig, frame, frames=times, interval=1000/o["animation_fps"], blit=False)
    animation.save(directory/"bezier_comparison.gif", writer=PillowWriter(fps=o["animation_fps"]), dpi=90)
    plt.close(fig)
