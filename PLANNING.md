# ICUAS — minimum-time CrazyRun reference trajectories

The parallel motor-thrust PPO milestone and live visualization tools are documented
in [motor_ppo/README.md](motor_ppo/README.md). Its isolated `.venv-rl` environment
does not change the trajectory optimizer's dependencies.

Offline Python research baseline comparing **cubic/quintic Bézier, cubic/quintic
B-splines and seventh-degree minimum-snap** reference
trajectories with **CasADi 3.7.2 and IPOPT**. No ROS, PX4 or Gazebo installation or
running simulator is needed. Gate order is fixed; crossing positions and segment
durations are optimized together. The objective is exclusively total lap time.

## Install and run

Use Python 3.9–3.12 with the pinned dependencies (verified on Python 3.9).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q tests/test_framework.py tests/test_multistart.py tests/test_splines.py
.\.venv\Scripts\python.exe icuas_rui_amit.py
```

On Linux/macOS, replace `.venv\Scripts\python.exe` with `.venv/bin/python`.
After activating the virtual environment, the command is simply:

```bash
python icuas_rui_amit.py
python icuas_rui_amit.py --no-animation
python icuas_rui_amit.py --no-plots --no-animation
python icuas_rui_amit.py --methods bezier5
python icuas_rui_amit.py --multistart
```

Edit the three files in `config/` to change the experiment. `--config DIRECTORY`
loads an alternative set of all three YAML files. `--output DIRECTORY` selects a
**new** output directory; an existing destination is rejected to prevent overwrites.
Otherwise a unique timestamp in the Europe/Lisbon timezone is used.

An exit code of **0** means every requested trajectory was accepted by both IPOPT
and independent validation. **2** means at least one method failed or produced an
infeasible candidate. Failed candidates are saved and explicitly labelled; solver
convergence alone is not acceptance. The script continues with the other method
if one fails. It never substitutes another solver or silently relaxes constraints.

## Corrected course and representation comparison

The active course is version 2: **old G7 becomes G1; old G1 through G6 become G2
through G7**. The mesh objects now appear in order `Cube`, `Cube.001`, ...,
`Cube.006`. Gate frames, collision names, labels, exports and finish checks follow
the new IDs. Active geometry/provenance live in `assets/crazyrun/course_v2/`;
the pinned source checkout is only needed to rebuild geometry.

| CLI method | Representation | Continuity at internal gates | Construction |
|---|---|---|---|
| `bezier3` | Piecewise cubic Bézier | C2 | Free inner control points, equality constraints |
| `bezier5` | Piecewise quintic Bézier | C2 | Free inner control points, equality constraints |
| `bspline3` | Clamped nonuniform cubic B-spline | C2 | Global control points, simple interior knots |
| `bspline5` | Clamped nonuniform quintic B-spline | C4 | Global control points, simple interior knots |
| `minsnap7` | Degree-seven minimum-snap interpolant | At least C3 | Shared knot derivatives eliminated by a linear solve |

Every method has exactly seven polynomial spans ending at seven free gate crossing
points. Physical span durations also define the B-spline knots and are optimized.
All five use the same dynamics/collision limits, initial conditions, post-finish
checks and strict independent validator; the outer objective remains lap time.

The cubic B-spline and C2 cubic Bézier have **the same curve space**. Differences
in results reflect numerical parameterization and convergence, not extra path
freedom. Quintic B-splines impose more continuity than quintic Bézier. Minimum-snap
chooses the exact unconstrained minimum integrated squared snap at each fixed set
of crossing positions/times, with prescribed initial velocity/acceleration and free
terminal derivatives; the outer NLP then varies those positions/times under all
physical constraints. Snap is a construction rule, not an extra lap-time penalty.
This restricted smooth family is not guaranteed faster or easier to solve.

The planner suite contains 32 tests, including spline extraction/continuity,
minimum-snap variational optimality, analytical duration derivatives, actual
IPOPT solves for every added representation, and release of seed-only constraints.

All representations export exact per-span Bernstein coefficients for the common
independent evaluator. B-splines also export their physical knot vector and global
control points. No SciPy optimizer is used.

The original corrected-course search used
`outputs/corrected_course_multistart/`: six shared starts for each of five methods
(30 attempts). `results/multistart_summary.json` records live progress and best
validated lap times; `results/multistart_attempts.csv` includes failures. Accepted
best polynomials are checkpointed immediately; comparison figures/GIF are made
after the batch completes. For only the original two methods, use
`--multistart --methods bezier3 bezier5`.

Resume an interrupted batch in the same folder with
`python icuas_rui_amit.py --resume outputs/corrected_course_multistart`.
It loads the saved configuration, retains completed attempts and runs only the
unfinished starts before refreshing the comparison figures and animation.

## Cubic feasibility and output retention

A failed local solve does not prove that the representation is infeasible.
More duration can reduce dynamic demands, but it does not correct a colliding or
wrong-direction path. A cubic starting with zero velocity and acceleration has
first span `p0 + (q1-p0)*s^3`; C2 continuity tightly couples subsequent spans.

Only the current corrected-course experiment is retained. Superseded experiment
outputs, animations and obsolete geometry caches have been removed. The original
source assets and provenance for the active geometry remain necessary inputs.
Current multi-start attempts are part of one experiment, not separate legacy runs;
their status and failures support selection of the best validated trajectory.

## Seven-segment structured multi-start

`--multistart` runs six starts for **each selected method**, keeping exactly seven segments
and the same original model, physical constraints, IPOPT tolerances, refinement
budget and 0.001 s validation. It changes initialization, not the primary problem.
The default requested first-segment times are **3, 4, 5, 6, 8 and 12 seconds**.
Crossing guesses use centres and alternating width/height/diagonal offsets at half
the admissible offset range. All selected methods receive identical input seeds.

The first auxiliary minimum-jerk solve holds the requested first duration and gate
offsets. The sampled feasibility-restoration solve frees gate offsets while keeping
that first duration. **Both restrictions are absent from the final minimum-time
NLP.** Uniform seed dilation is disabled in this mode so it cannot erase the requested
duration differences. An unsuccessful initializer may supply its finite iterate if
the requested first duration was preserved; otherwise the explicit structured seed
is retained. Failures and the actual polynomial entering primary optimization are
saved. These initializers do not establish feasibility.

Starts execute sequentially, reversing the method order on alternate seeds. Every
attempt receives the complete configured refinement/validation procedure; none is
accepted on a coarse-only check. Only independently validated, IPOPT-successful
attempts compete for best lap time. A failed fast candidate cannot displace a valid
slower solution. The prior single-start experiment is a reference only, never
silently inserted as a new multi-start attempt.

Each attempt runs in a separate hidden worker process so a native solver crash
cannot terminate the entire search. The coordinator checkpoints worker PID and
elapsed time every 30 seconds, records abnormal exits and continues. A common
2,400-second wall-time guard applies to each worker. Failed IPOPT calls receive
bounded diagnostic sampling (at most 10,000 points); they remain ineligible for
selection. Successful candidates still require the original full 0.001 s validation
and unchanged tolerances. Raw polynomial candidates and initialization checkpoints
are saved before independent validation. Total search planning time includes
worker startup, result export and unsuccessful attempts.

The experiment directory contains:

```
attempts/<method>/<start_id>/requested_seed.json
attempts/<method>/<start_id>/configuration_snapshot.yaml
attempts/<method>/<start_id>/results/  # Solution, CSV, validation and IPOPT logs
results/multistart_summary.json       # Updated after every attempt; current status
results/multistart_attempts.csv       # Includes unsuccessful attempts
results/<method>_solution.json        # Best accepted attempt, or explicitly unaccepted display fallback
```

Root plots and the GIF compare the best validated solutions; the computation-cost
panel counts **all** attempts and their validation. CSV/JSON distinguish the winning
attempt's cost from total search cost. Unattributed wall time from exceptional
failures remains in total planning cost and is explicitly flagged if an exact
solver-time breakdown is unavailable. A sample-export cap protects against huge
durations in failed candidates; the full continuous polynomial is always retained
and any coarser diagnostic CSV interval is recorded. Multi-start does not prove
global optimality.

## Verified source geometry and physical parameters

Primary sources:

| Repository | Pinned commit |
|---|---|
| [LASER Crazyflie](https://github.com/laser-robotics-research/laser_crazyflie) | `0944388bd22c32618f12130811fe55f32c90a2c0` |
| [LASER UAV System](https://github.com/LASER-Robotics/laser_uav_system) | `07ea9d73c6c6a30462ca311e71caccaca22529b6` |
| Upstream simulation component definitions, referenced by Crazyflie README | `d9f1be869a32104d0cfd855b468d2c10c0116771` |
| Additional Gazebo motor implementation audit | `dc0d250317d9b69bf25eab40b1f74656b2615579` |

`assets/crazyrun/source/` is the local extraction cache for original meshes and model files. It is excluded from Git.
`assets/crazyrun/course_v2/provenance.json` records the commits, original paths, SHA-256
hashes, collision correction and extraction checks. Its `geometry.npz` contains the
offline numerical geometry. No network requests occur during experiments.

**Important source discrepancy:** the obstacle OBJ contains seven gates, but the
original STL contains only six. New G7 (formerly G6, `Cube.006`), including both supports, is absent
from the STL. The approved local correction adds its 216 OBJ triangles to the
original collision triangles. The corrected collision scene has 1,668 triangles,
including the base. The upstream source files remain unchanged. Future Gazebo
experiments must apply the equivalent G7 correction to match this planning scene.

Gate centres are opening centres, not centroids of their supporting assemblies.
They and the more precise normal angles were extracted from the OBJ. Model/world
transforms are identity and mesh scale is one. Frames are right-handed:
`R = [normal, width_direction, vertical]`, stored in world coordinates, radians.
The configured Start → G1 → ... → G7 order comes from the requested racing task;
normal signs agree with its inter-gate approach and departure directions.

Gate openings are 0.50 × 0.50 m, external dimensions 0.60 × 0.60 m and frame
depth 0.05 m. Each gate has four bar boxes and two support boxes; the base slab
and starting platform add two boxes, for **44 boxes** total. Extraction checks
that each obstacle triangle is wholly enclosed by at least one bar/support box.
The support boxes conservatively fill their changing footprint over their height.
The 5 × 5 m ground footprint is an obstacle, not a horizontal flight boundary.
The platform top is at z=0.058415 m.

The baseline additionally treats the audited ground-top elevation z=0 as an
**infinite conservative ground plane**, to select above-ground flight and avoid
sampled paths tunneling through the finite slab. This does not impose X/Y limits.
It is an explicit additional environment assumption; set `ground_plane_z: null`
to use only the original finite ground mesh. The plane is constrained and checked
independently alongside the original boxes and triangles.

The rendered model mass is exactly **0.02803 kg**: 0.025 kg body, four 0.00075 kg
propellers and three 0.00001 kg sensor links. The nominal controller mass therefore
matches the baseline with enabled ground truth and without the optional AI-deck.
The manager YAML's body-mass comment is misleading. The assembled inertia diagonal
matches the configured `[2.0474e-5, 2.1055e-5, 3.6425e-5]` after rounding; the SDF
retains off-diagonal terms omitted by this controller approximation.

The model has `kf=1.2819184e-8 N/(rad/s)^2`, `km=0.005964552 m`, maximum rotor
speed 3052 rad/s, and 0.0125/0.025 s motor acceleration/deceleration time constants.
`T_j=kf*Omega_j^2` and reaction torque magnitude is `km*T_j`; the calculated
individual maximum is 0.1194069 N. Motor command-map coefficients are marked as
provisional upstream. They are recorded, not used to fabricate motor commands.

The 0.075 m drone sphere contains the transformed body and swept propeller meshes
(conservative swept envelope approximately 0.07036 m). The 0.020 m safety margin
makes the effective radius **0.095 m**, leaving crossing bounds ±0.155 m in u/v.
The propeller visual mesh reaches 0.023 m radius, slightly beyond the nominal
0.0225 m SDF parameter; the enclosure check used the larger visual geometry.

### Physical limits, configuration limits and assumptions

| Setting | Baseline | Origin / interpretation |
|---|---:|---|
| Individual motor thrust | 0–0.1194 N | Model-compatible actuator magnitude; not allocated in this baseline |
| Collective thrust maximum | 0.40 N | Controller configuration |
| Body rate magnitudes | 10, 10, 4 rad/s | Controller configuration, marked for tuning upstream |
| Speed magnitude | 3 m/s | PMM planning restriction; set `velocity_limit: null` to disable |
| PMM acceleration parameter | 14 m/s² | Recorded only; not imposed as an arbitrary acceleration bound |
| Gravity | 9.8 m/s² | Approved correction: world omits gravity; SDFormat 1.6 default is 9.8 |
| Tilt | 60° | Approved configurable modeling assumption; not a verified Crazyflie controller limit |
| Minimum thrust | 0.001 N | Numerical attitude nonsingularity assumption |
| Minimum duration | 0.001 s | Numerical denominator bound |
| Minimum gate-normal speed | 0.01 m/s | Small positive directed-crossing threshold |
| Collision smoothing | 0.00001 m | Conservative numerical approximation scale |

Gravity 9.81 can be selected explicitly, but then differs from the unmodified
world default. Spawn is p=[0,0,0.2], v=a=0, yaw=0. Ground-truth output uses negative
spawn offsets upstream; do not interpret its spawn-relative positions as world
coordinates. No separate takeoff is planned, and the lap timer starts at t=0.

## Mathematical model

Seven segments end at seven independently optimized opening positions:

```
q_i = c_i + R_i @ [0, u_i, v_i]
P_i,0 = q_(i-1) ; P_i,d = q_i ; q_0 = initial position
minimize sum(dt_i)
```

Shared endpoints are expressions, not duplicate optimization variables. Internal
control points, u/v and segment durations are optimized simultaneously. Gate centre
offsets have no objective penalty. Initial velocity and acceleration eliminate the
first two internal control points. Lap geometry/time uses **57 cubic / 99 quintic
variables** and **36 continuity equalities**. A shared post-finish exit-time variable
and exit-plane equality make the actual primary NLP **58 / 100 variables and
37 equalities**. This exit time is not included in the objective.

One degree-generic Bernstein implementation provides analytical derivatives:

```
p^(r)(s) = d!/(d-r)! / dt^r * sum B_(k,d-r)(s) * Delta^r P_k
```

Continuity is C2 in physical time. Cubic jerk is constant within each segment;
global C3 is intentionally not imposed. With prescribed crossings, durations and
initial v/a, the cubic control points are completely determined. Its first segment
with v0=a0=0 is `p0+(q1-p0)*s^3`. This restrictive seven-segment parameterization
may be infeasible on the circuit; the framework reports that outcome rather than
adding segments or weakening the cubic problem.

The drag-free differential-flatness model is `F=m*(a+g*e3)`, `f=norm(F)` and
`b3=F/f`. Body coordinates are FLU; world Z points up. Attitude is body-to-world
`Rz(yaw) Ry(pitch) Rx(roll)` using **exact ZYX Euler yaw**, constant at initial yaw.
For zero yaw, roll=`atan2(-b3_y,hypot(b3_x,b3_z))` and
pitch=`atan2(b3_x,b3_z)`. Analytical jerk reconstructs `omega=vee(R.T Rdot)`.
Body angular rates are not Euler-angle derivatives; body yaw rate can be nonzero
despite constant Euler yaw. The positive thrust and upright tilt constraints avoid
attitude singularities. Tiny denominator floors protect infeasible IPOPT iterates;
they do not replace feasibility constraints.
Initial angular rates were not prescribed: they are reconstructed from the initial
jerk and may be nonzero even when initial translational velocity and acceleration
are zero.
Gazebo's motor model also includes rotor drag and rolling moments. These are
neglected here, consistent with the controller's configured zero translational
drag approximation; the reference model is not an exact reproduction of the full
Gazebo plant.

At normalized segment nodes, the NLP constrains speed magnitude (optional),
collective thrust, tilt, body-rate components and all obstacle clearances. Endpoints
are included. Gate endpoints also require positive normal velocity. No independent
14 m/s² acceleration bound, energy cost, length cost or smoothness penalty is used.

For box-local position y and half-extents h, exact signed distance is
`norm(max(q,0))+min(max(q),0)`, where `q=abs(y)-h`. Its interior term is essential:
exterior squared distance has zero gradient inside solids and impaired restoration
in development runs. The final IPOPT constraint uses a conservative C2 lower bound.
Replace absolute value by `sqrt(y*y+eps*eps)-eps`; call the resulting gap z.
Replace positive part by `H(z)=0` for z≤0, otherwise `z^3/(z^2+eps^2)`.
The exterior term is `sqrt(sum(H(z)^2)+eps^2)-eps`. For the interior term, take the
lower soft maximum `m=eps*log(sum(exp(z/eps)))-eps*log(3)` and use
`(m-sqrt(m*m+eps*eps))/2`. Log-sum-exp is explicitly shifted by the largest z to
avoid overflow in values and derivatives. Each term underestimates the corresponding
exact term. Enforcing their sum ≥ effective_radius is conservative, preserves useful
interior gradients and introduces no separating-plane or integer decision variables.
The result is checked against exact boxes and original triangles.

## Initialization, refinement and independent validation

Both degrees start with gate-centre knots, distance/default-speed duration estimates
and an equality-constrained minimum-integrated-squared-jerk interpolation computed
with NumPy linear algebra. Chord-time interpolation caused severe cubic oscillations,
so **both degrees then use the same IPOPT time-allocation initialization phase**:
minimize integrated squared jerk with total seed time fixed, gate offsets free,
initial/C2/direction constraints active, and a seed-only 0.05 s duration floor.
This small auxiliary problem has no collision constraints. It is limited to 1,000
iterations / 30 CPU seconds and uses exact Hessians. Failure falls back explicitly
to the original interpolation and is recorded. With zero initial v/a, a common
uniform time-dilation policy gives comfortable speed, thrust, tilt and rate limits
without changing geometry or continuity. For nonzero initial v/a dilation is skipped
to preserve the specified conditions. Initialization status, iterations, computation
time and dilation factor are saved. These are seed-generation calculations;
**the accepted trajectory's objective remains exclusively minimum lap time**.
Neither initializer is claimed to be collision feasible. No random initialization
is used. Initialization computation is included in total solver/planning cost.

Before primary minimization, both methods also run the same fixed-total-seed-time
minimum-jerk feasibility-restoration solve with all sampled primary constraints.
This phase is capped at 500 iterations / 60 CPU seconds; success and fallback are
recorded separately. A failure retains the previous seed. This reduces the risk of
primary minimum-time iterations starting in a colliding geometry. It is still only
initialization: dense validation and refinement follow the pure lap-time solve.

IPOPT is the sole nonlinear optimizer. Both methods use identical tolerances,
20 initial intervals per segment and the same physics and collision model.
Both use exact Hessians and MUMPS, with a 300 s IPOPT CPU-time cap
and 1,500-iteration cap per solve. These are configurable computational limits,
not trajectory constraints. The initial full-circuit exact-Hessian setup was
interrupted after over six minutes and approximately 2.8 GB memory use; it produced
no accepted solution. Limited-memory Hessians alone did not fix that graph cost.
The final implementation uses mapped local CasADi kernels, restoring practical
exact-Hessian construction. Solver/initialization development attempts under earlier
settings are separate from the final comparison and retained as interrupted diagnostics.
For refinements 4 and 5, both methods use the same smaller initial barrier
parameter (`late_refinement_mu_init=1e-5`) to retain a near-feasible iterate rather
than moving far toward the centre of thousands of inactive obstacle constraints.
The current objective is nonconvex; solutions are local results, not proven global
minima. An optional cubic-to-quintic degree-elevation diagnostic is saved separately
from the primary comparison and never changes its initialization or reported cost.

Independent validation evaluates NumPy derivatives and flatness expressions at
0.001 s and explicitly includes **both sides of every knot**. It checks initial
conditions, C2 continuity, dynamic limits, exact signed box distances and original
triangle-mesh distances. Gate-plane intersections are found from polynomial roots,
including roots inside segments. Direction, admissible opening, expected crossing
time and unintended earlier opening crossings are checked. Jerk and body-rate jumps
are quantified using Euclidean jump magnitudes.

A configurable 200,000-sample budget prevents pathological failed candidates with
enormous durations from exhausting validation resources. If exceeded, coarse
diagnostic metrics are saved and the candidate is **rejected as incompletely
validated**. This budget never permits acceptance at a reduced validation resolution.

A final-gate endpoint alone is insufficient for sphere clearance through frame
depth. The last polynomial continues until the drone centre clears the exit by
effective radius + half-depth + 0.001 m. An extra optimized duration (bounded by
the configurable 1 s horizon) and an exit-plane equality require that continuation
to exist. Dynamics, collisions and positive gate-normal velocity are constrained
through it, initially at 20 intervals; this interval count doubles at each refinement.
Independent validation finds the exact exit-plane polynomial root and samples up to
that root, without imposing constraints one sample beyond the required exit.
Neither the continuation duration nor its display is added to the lap time.
This is a conservative terminal policy: the same last polynomial must safely extend,
rather than switching to a different post-finish control law. Animation never
extrapolates the lap reference and marks finished drones explicitly.
Animation is capped at 600 frames, adapting the common physical-time step if needed.

If validation fails between collocation nodes, violating locations are added and
the previous trajectory initializes a new solve. At most five refinement rounds
are allowed by default. Unresolved violations produce an infeasible result. A
failed IPOPT solve is retained as a candidate but is never accepted. Finite sampling
is **numerical validation, not a continuous-time collision or dynamics certificate**.

Collective-thrust/body-rate feasibility is not full actuator feasibility. Torque
allocation, individual motor commands and motor response dynamics are not imposed.
Nonzero body-rate jumps would require impulsive torque in an ideal rigid-body
model. These limitations apply to both degrees and matter for future tracking.

## Outputs and reconstruction

Each experiment writes:

```
outputs/<experiment>/
  results/
    comparison.csv
    gate_crossings.csv
    bezier3_trajectory.csv
    bezier5_trajectory.csv
    bezier3_solution.json
    bezier5_solution.json
    configuration_snapshot.yaml
    solver_statistics.json
  figures/       # Six figures, each PNG and PDF
  animations/bezier_comparison.gif
```

CSV samples contain physical time, segment id, position, velocity, acceleration,
jerk, ZYX attitude, collective thrust and body angular velocity, with units in column
names. Solutions retain polynomial degree, control points, durations, yaw, optimized
crossing positions/offsets/times, validation, objective and solver history.

`comparison.csv` contains all requested performance metrics. Maximum independent
constraint violation is a raw maximum across different units; inspect the explicit
per-unit residuals and their configured tolerances in JSON for physical meaning.
The NLP separately records inequality/equality residuals in the formulation's
scaling and counts. Dynamic and obstacle inequalities are normalized; gate,
duration, ground-plane and continuity expressions retain their documented SI units.
Geometric clearance means distance from the **effective sphere**, so zero denotes
the configured safety boundary; physical-body clearance is 0.020 m larger.

Timing uses `time.perf_counter()`: construction, IPOPT execution, independent
validation, plotting and animation are separate. Total planning includes every
construction/solve/validation round. `refinement_s` is an overlapping subtotal of
rounds after the first; do not add it again. Hardware, Python/CasADi versions and
geometry hash are recorded. Lap-time percentage improvement is reported only if
both primary methods are accepted; one circuit does not establish universal superiority.
Solver execution wall time measures the `Opti.solve()` call, including first-call
CasADi backend initialization; symbolic problem construction is timed separately.

Restore a saved reference without reoptimizing:

```python
import json
from configuration import load_config
from trajectories import Trajectory

config = load_config()
with open("outputs/<experiment>/results/bezier5_solution.json") as stream:
    solution = json.load(stream)
trajectory = Trajectory.from_dict(solution, config["quadrotor"])
reference = trajectory.evaluate(0.5)  # physical seconds
# position, velocity, acceleration, jerk, snap, rpy, thrust, omega, tilt
```

Out-of-domain evaluation raises an error. Gate objects are inputs and are never
mutated with method-specific results.
At an internal knot, `evaluate(t)` selects the following segment. Position,
velocity and acceleration are continuous; jerk and snap are one-sided segment
derivatives, not a claim of global C3/C4 regularity. Both knot sides are retained
in independent validation and jump metrics.

## Files and extension points

`geometry.py` owns reusable environment geometry; `trajectories.py` owns polynomial
evaluation; `dynamics.py` owns yaw and flatness; `optimization.py` owns Opti/IPOPT;
`validation.py` owns numerical acceptance; `visualization.py` owns plots/animation;
`reporting.py` owns exports; `icuas_rui_amit.py` runs the experiment. `configuration.py`
loads and checks the YAMLs. Future representations can implement the same numerical
reference interface and supply their symbolic expressions to the optimizer.
MINCO, MPC, RL, ROS messaging and low-level control are intentionally outside scope.

To reproduce mesh extraction from the pinned reference checkout:

```bash
python tools/extract_environment.py /path/to/laser_crazyflie
```

This checks the commit, retains source hashes, verifies conservative gate enclosures
and rebuilds the geometry and gate configuration. It is not required for normal runs.
