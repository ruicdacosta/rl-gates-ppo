# Four-motor expert and imitation learning

## RPM-aware imitation

The new actor maps 32 observations through three 128-unit tanh layers to four independent motor outputs. The original 28 features are unchanged. The last four are measured RPM in FR, BL, FL, BR order, normalized as twice the fraction of maximum RPM minus one. The actor has no reference trajectory, phase clock or TVLQR input. The deterministic output limiter uses the measured motor speeds to predict the next ten motor transients. It scales commands if needed to respect the delivered thrust limit. The simulator still checks the original physical bounds. This assumes motor speed measurements are available. No hardware validation has been performed.

The [collector](recovery.py) reused the TVLQR expert and the original three batches of 100 launches, regenerating observations from simulator states. Random recovery segments start throughout the track and last 48 control steps. The following numbers are Gaussian standard deviations per component before filtering. Attitude noise uses a rotation vector. RPM noise is proportional to current motor speed.

| Group | Position | Velocity | Attitude | Body rate | Rotor speed | Examples |
|---|---:|---:|---:|---:|---:|---:|
| Launch | fixed | 0.05 m/s | 0.03 rad | fixed | fixed | 123,900 |
| Small | 1 cm | 0.05 m/s | 1° | 0.10 rad/s | 1% | 316,128 |
| Medium | 3 cm | 0.15 m/s | 3° | 0.30 rad/s | 3% | 309,408 |
| Large | 5 cm | 0.30 m/s | 6° | 0.60 rad/s | 5% | 102,720 |
| DAgger | Learner visits | | | | | 341,569 |

Recovery windows must start within physical limits on the expected gate side, remain active, finish on the expected leg and recover within 35 mm and 0.20 m/s of the reference. These are local recovery labels. They do not measure full-lap robustness. Physical parameters stay nominal.

The [trainer](rpm_train.py) samples equally across the four initial datasets and balances legs within each. After 4,000 cloning updates it starts 24 DAgger rounds. Each round aggregates local 56-step windows from mixed policy and teacher execution, including launches. Teacher execution probability falls from 80% to zero. The labeler aligns to the nearest compatible reference state within 12 ticks, biased toward the expected time. It discards states outside the matching leg or more than 13 cm from the aligned point. DAgger receives one third of the training draws after aggregation starts.

Of 16,000 updates, validation selected **8,000** with 100/100 completions in 4.08285 s. At that point 114,206 DAgger examples were available. The final pool contained 1,193,725 examples. Later updates sometimes degraded completion. The selected [weights](../artifacts/rpm_imitation.msgpack) finished 100/100 new launch perturbations in 4.08274 s on average. The test uses new episodes, fixed position, velocity and attitude noise as in the launch group, and a 6.5 s cutoff. It does not test robustness to large mid-flight disturbances. The first experimental run without motor protection failed to complete validation laps. DAgger launch sampling also changed between runs, so the comparison cannot isolate the effect of protection.

Run these commands from the repository root in the RL environment. Use a fresh output directory for a new training session. The last command continues from a completed imitation run or waits for its test file.

```sh
python -m motor_il.recovery
python -m motor_il.rpm_train --protect
python -m motor_il.rpm_pipeline outputs/rpm_il_protected
```

In another terminal, `python -m motor_il.progress` serves the [progress viewer](http://127.0.0.1:8770/). The [pipeline](rpm_pipeline.py) requires at least 98/100 successful validation and test laps and a mean below 5.094193 s on each. It schedules 5,000 performance updates with 256 environments. The first 30 updates fit the critic with the actor frozen. Randomized PPO starts after a successful performance improvement with at least 98% independent completion, using the existing adaptive curriculum with 25% nominal episodes. The earlier frozen runs have separate output paths.

An optional fallback via `python -m motor_il.smooth_teacher` followed by `python -m motor_il.recovery --smooth` and `python -m motor_il.rpm_train --smooth --protect` uses a different, smoother trajectory. It requires the tracking reference generated below. This was not the selected teacher.

## Time-varying LQR expert

The [controller](tvlqr.py) linearizes the exact ten-substep RK4 transition along each verified reference and solves a finite-horizon Riccati recursion backward. Every 10 ms it uses the current 17-state simulator measurement and the reference at that time. The quaternion is sign-aligned before subtraction. Rotor speeds are scaled by 20,000 RPM. The four feedback outputs adjust normalized motor speed demands, which are squared and multiplied by maximum motor thrust to obtain commands in newtons.

The controller clips individual and collective commands. As motors spin up faster than they spin down, delivered thrust can still exceed the collective limit during a transient. A predictor computes the four first-order motor responses at each upcoming millisecond. If needed, bisection reduces the four speed demands by a common factor. The unmodified simulator checks the actual result.

The [planner](tracking_reference.py) uses the 3.888 s lap as a starting guess. It reserves control authority by tightening speed, tilt, collective thrust and obstacle constraints during planning only. Both additional solves reached their iteration limit and passed independent nominal replay. The simulator still imposes the original limits.

| Reference | Nominal time | No feedback | Base LQR | Tight LQR | Soft LQR |
|---|---:|---:|---:|---:|---:|
| Fastest verified | 3.888 s | 0/100 | 14/100 | 1/100 | 33/100 |
| Intermediate | 4.083 s | 0/100 | 99/100 | 90/100 | 100/100 |
| More clearance | 4.234 s | 0/100 | 100/100 | 96/100 | 100/100 |

These are paired validation starts at seed 2026. Each velocity component has 0.05 m/s Gaussian standard deviation and each initial rotation-vector component has 0.03 rad standard deviation. Position is fixed. No parameter, sensor or wind disturbances are included. Each batch also includes a separate exact hover excluded from the counts. Among controllers completing all validation starts, the fastest mean to the nearest millisecond wins, with less frequent command clipping breaking ties.

The **intermediate reference with soft gains** completed 499/500 new starts at seeds 8101–8105. One exceeded the speed limit. The successful mean was 4.0833 s. This controller has access to full state, including RPM and a reference clock. The learned policies have different information. The test measures initial-error recovery in simulation.

The [expert archive](../artifacts/tvlqr.npz) contains scaled reference states, normalized motor demands and feedback gains. The [report](../artifacts/tvlqr.json) contains validation, test results and dataset counts. Reproduce in the RL environment from the repository root with these commands.

```sh
python -m motor_il.tracking_reference
python -m motor_il.tracking_reference --intermediate
python -m motor_il.tvlqr
python -m pytest -q tests/test_tvlqr.py
```

The last simulation stage writes `outputs/tvlqr/imitation_dataset.npz` with 28-element observations, four expert thrust labels in newtons, episode IDs and tick indices. Seeds 8201–8203 supplied 300 successful laps and 123,900 examples. The trajectories converge quickly. Include recovery examples during subsequent DAgger training and split data by episode. The existing imitation trainer below still targets the older expert.

The previous networks remain available in `artifacts/imitation.msgpack` (4,000), `performance.msgpack` (4,860), `frozen_robust.msgpack` (best validated, 5,700) and `frozen_robust_last.msgpack` (6,351). The earlier `robust.msgpack` is the published 5,059 benchmark.

## Original quintic expert

The expert uses the original optimized quintic geometry as its seed. A constrained
C4 quintic spline fit removes jerk/body-rate jumps and moves the gate offsets
25% toward the opening centres for tracking clearance. It is exported as exact
degree-five Bezier spans. Retiming and geometric-feedback gains are searched
under the unchanged motor-level simulator and constraints. The selected reference
has time scale 1.3, a 5.176 s geometric timing and an actual 5.168 s motor lap.
It is a feasible demonstration, not a certified minimum-time motor optimum.

The plant and its controls are shared with the baseline: 17-state Crazyflow plant including
four motor RPM states, four independent thrust commands in newtons,
policy at 100 Hz, normalized-quaternion RK4 at 1 kHz, the same gates and collision,
speed, tilt, body-rate, per-motor and collective limits. The expert reserves 10%
collective-command headroom for motor-lag transients; the plant limit is unchanged.
The reference tracker generates demonstrations only. **The learned policy applies
four motor commands directly, without a tracker or inner controller.**

The four-input reference is in `quintic_motor_controls.csv` and
`motor_demonstration.npz`. The CSV contains FR/BL/FL/BR commanded and delivered
thrusts alongside the complete physical state. A saved-command open-loop replay
reproduces the successful nominal demonstration. `quintic_motor_reference.json`
contains the quintic geometry, and `motor_reference_audit.json` records validation.
The expert completed 16/16 validation and 128/128 demonstration laps in the initial
checks. The first collection provides 66,944 observed-state / expert-action pairs.

Training warm-starts the same 28→64→64→64→4 actor from the frozen initialization in `artifacts/initial.msgpack`. It uses
supervised motor-thrust loss, followed by DAgger: the expert labels states visited
by mixtures of the learner and expert. The supervised optimizer updates the actor using expert labels. Training
and evaluation begin at the official start, with the original velocity/attitude
perturbations. Every selected learner must be assessed in closed-loop full laps;
low prediction error alone is not sufficient. The best validation checkpoint is
selected before a final 100-start test on seed 2081. The frozen baseline is tested
on the same seed. The paired viewer uses a separate seed 2071 and fixed episode 0.

```powershell
.\.venv-rl\Scripts\python.exe -m motor_il.build_expert
.\.venv-rl\Scripts\python.exe -m motor_il.train --updates 8000
.\.venv-rl\Scripts\python.exe -m motor_ppo.dashboard --run outputs/motor_imitation --port 8766
.\.venv-rl\Scripts\python.exe -m motor_ppo.compare_watch --run outputs/motor_imitation
```

Do not launch a second trainer into an existing active experiment. The main page
and `compare.html` show the frozen orange baseline and blue imitation policy,
with synchronized playback and per-gate split times. `best.msgpack` retains the
best validated policy, while `latest.msgpack` may represent an unsuccessful
training candidate. No timestamped checkpoint archives are created.

## Reproducing the demonstrations

Run from the root with the learning environment. The bundled initial network is the earlier racing policy at update 4320. The archive contains only parameters and the training index. The experiment creates a fresh supervised optimizer. The demonstration builder checks 48 combinations of retiming, retained crossing offset, position gain and rate time constant. It rejects unsuccessful flights, selects the fastest successful nominal flight and then validates the teacher on perturbed starts.

The C4 reference has continuous derivatives through snap. The fit constrains the first four derivatives at the start, retains 75% of each optimized gate offset for the selected profile and extends beyond the final plane for clearance. The nominal CSV stores one row per command interval, while the NPZ stores one additional terminal state. Commanded and delivered thrust differ because the rotor speeds respond over time.

## What the learner sees

The 28 inputs are documented in the [controller guide](../motor_ppo/README.md). The learner has no access to the expert trajectory or its time index. Behavior cloning begins with successful expert demonstrations. At steps 2001, 4001 and 6001 the collection process draws new trajectories with teacher probabilities 0.75, 0.50 and 0.25. Expert labels on states reached by the learner teach it to recover from its own errors. The training buffer retains the latest 250,000 examples.

Each step samples 4,096 examples. The main loss is the mean squared motor command error normalized by hover thrust. A latent action error term with weight 0.001 stabilizes the inverse mapping. Adam uses a learning rate of 0.0001. Evaluation runs every 250 steps. The selected step 4000 completed all 100 independent starts on seed 2081, averaging 5.1943 s against 5.8598 s for the initial network. This comparison concerns the improvement from imitation. The main benchmark uses a different seed and includes both subsequent PPO policies.
