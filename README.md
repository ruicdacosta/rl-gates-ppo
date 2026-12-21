# CrazyRun | Seven-gate drone racing

A quadrotor races through seven gates using four independent motor thrust commands. This project compares a time-varying LQR controller (TVLQR) with neural policies trained by imitation and proximal policy optimization (PPO). The central question is how much racing speed survives an unexpected disturbance.

![Nominal TVLQR path through gates 1 to 7 and completion rates across 1,000 mixed trials per controller](artifacts/overview.svg)

**[Download the offline replay](https://raw.githubusercontent.com/ruicdacosta/rl-gates-ppo/main/artifacts/four.html)** | [Per-gate results](docs/results.md) | [Experiment guide](docs/experiments.md) | [Benchmark data](artifacts/disturbance_results.json)

## Present the demo

1. Save [four.html](artifacts/four.html) and open it locally in a modern browser. All flight samples are embedded. No server, Python installation or internet connection is needed for playback.
2. Choose **Overlay** to compare paths, or **Side by side** to follow individual drones. Drag to rotate and scroll to zoom. Click a timing row to pause at the fastest crossing.
3. Switch **Reference** from TVLQR to **Optimal control**. The precomputed four-motor sequence completes a nominal lap in **3.888 s**. This is a feasible simulated result. Global optimality is unknown.
4. Use **Flight history** to inspect velocity, attitude and acceleration. The replay shows a common hover start. The results below measure recovery in separate randomized trials.

## What the experiments show

TVLQR finished the most disturbed laps. Recovery PPO had the lowest average time on successful unpushed laps but completed fewer disturbed flights. The five additional mixed completions for recovery imitation are too few to establish an improvement over the original network.

| Controller | Unpushed laps | Mean successful lap | Mixed disturbances |
|---|---:|---:|---:|
| [TVLQR](artifacts/tvlqr.json) | 200/200 | 4.0833 s | **915/1,000** |
| [RPM imitation](artifacts/rpm_imitation.json) | 194/200 | 4.0809 s | 698/1,000 |
| Recovery imitation | 195/200 | 4.0803 s | 703/1,000 |
| Recovery PPO | 194/200 | **4.0786 s** | 677/1,000 |

The benchmark covers 14,400 simulated flights. Each controller faces 200 unpushed starts, 2,400 scheduled lateral pushes across six legs and two intensities, and 1,000 mixed cases. Mixed cases include lateral, vertical and angular impulses, short gusts and repeated disturbances. Trials share random draws across controllers. All use mild physical and sensor uncertainty, 10 ms observation delay, model-based prediction and a 1% thrust reserve. The strongest neural recovery gap appears between G2 and G4. TVLQR struggles most on the approach to G7.

## Quick start

Clone the project and run commands from its root. The first check uses only the Python standard library. It checks recorded samples, checkpoint hashes and benchmark coverage without simulating a flight.

```powershell
git clone https://github.com/ruicdacosta/rl-gates-ppo.git
cd rl-gates-ppo
python -m motor_il.verify
```

For simulation and training, use **Python 3.12**. The tested platform is Windows on CPU. The [full environment lock](requirements-rl.lock) records the package versions. [Direct dependencies](requirements.txt) are also listed separately.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-rl.lock
python -m motor_ppo.four_replay
python -m pytest -q
```

The simulator regenerates the interactive page at `outputs/replay/four.html`. The first run compiles JAX functions. The [experiment guide](docs/experiments.md) covers optimization, learning, matched evaluations and output locations. Local runs write to `outputs/` and leave published weights intact.

## How a flight works

- **Plan.** [Direct shooting](motor_ppo/free_time.py) optimizes motor commands and gate crossing times. Every accepted sequence must pass an independent simulator replay. The clock stops at G7, and the vehicle must continue forward until it clears the frame.
- **Track.** [TVLQR](motor_il/tvlqr.py) linearizes dynamics along a reference with additional tracking margins. Its feedback gains vary with the trajectory clock. The selected reference takes about 4.083 s.
- **Learn.** [Imitation](motor_il/rpm_train.py) uses expert examples and relabels states visited by the learner. The actor has 32 inputs, three 128-unit hidden layers and four outputs. The inputs describe body velocity and rates, attitude, two gate positions and normals, previous commands and rotor speeds. The deployed simulation policy uses no expert trajectory.
- **Recover.** [Disturbance training](motor_il/disturbance_train.py) preserves routine commands, learns corrections from TVLQR and fine-tunes with parallel PPO. A [predictor](motor_ppo/robustness.py) propagates the delayed measurement using the last four issued commands and nominal physics.
- **Simulate.** The [shared environment](motor_ppo/environment.py) sends thrust in newtons to the front-right, back-left, front-left and back-right motors at 100 Hz. RK4 advances rigid-body and rotor dynamics at 1 kHz. The nominal mass is 28.03 g. The speed, tilt and collective thrust limits are 3 m/s, 60° and 0.400 N. See [vehicle](config/quadrotor.yaml), [race constraints](config/optimization.yaml) and [gate order](config/environment.yaml).

## Scope and provenance

This is a **simulation research project**. It has no hardware flight interface or competition-specific integration. The model omits aerodynamic drag and propeller gyroscopic inertia. The disturbance ranges and fixed sensor delay are experimental. Real sensing, radio latency, airframe parameters and the event rules still need validation before competition use.

The course derives from [LASER Crazyflie](https://github.com/laser-robotics-research/laser_crazyflie). The corrected geometry includes the missing final gate using 216 triangles from the OBJ model. [Geometry provenance](assets/crazyrun/course_v2/provenance.json) records the upstream revisions and gate mapping. The [extraction tool](tools/extract_environment.py) is only needed to rebuild the course.
