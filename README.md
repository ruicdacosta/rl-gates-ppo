# Racing through seven gates with four independent motor commands

## Mid-flight disturbance results

**TVLQR recovered most often.** The new imitation candidate finished five more of 1,000 mixed trials than the original network. That small difference does not establish a reliable improvement. PPO was fastest on successful unpushed laps but lost completions under disturbance. The original RPM policy remains the neural baseline. The [full results](artifacts/disturbance_results.json) include seeds, checkpoint hashes, selection scores, failure counts for lateral tests and exposure counts for the mixed cases. See [training and reproduction](#training-with-disturbances).

Each controller ran 3,600 simulated flights under mild physical and sensor uncertainty, with 10 ms observation delay, nominal state prediction, a 0.396 N controller cap and the same 0.400 N race limit. TVLQR has a trajectory clock and nominal reference. The networks use 32 observations and four independent motor commands. The four controllers share random draws within each test. The existing four-flight viewer below contains earlier nominal recordings.

| Controller | No push, completed | Mean successful lap | 0.10 m/s lateral | 0.20 m/s lateral | Mixed cases |
|---|---:|---:|---:|---:|---:|
| TVLQR | 200/200 | 4.0833 s | 1125/1200 | 891/1200 | 915/1000 |
| Original RPM imitation | 194/200 | 4.0809 s | 936/1185 | 500/1185 | 698/1000 |
| [Recovery imitation, update 150](artifacts/disturbance_imitation.msgpack) | 195/200 | 4.0803 s | 928/1185 | 507/1185 | 703/1000 |
| [Recovery PPO, update 48](artifacts/disturbance_ppo.msgpack) | 194/200 | 4.0786 s | 906/1174 | 436/1174 | 677/1000 |

### Single lateral impulse by leg

Each cell gives percent completion after the smaller and larger pushes, respectively. The same 200 launches were replayed for each leg and intensity. Only flights that reached the push are counted. The pooled totals above reuse starts and should not be treated as independent samples.

| Leg | TVLQR | Original RPM | Recovery imitation | Recovery PPO |
|---|---:|---:|---:|---:|
| G1–G2 | 100 / 82 | 91.0 / 29.1 | 87.9 / 28.6 | 82.8 / 16.7 |
| G2–G3 | 100 / 64 | 51.3 / 21.1 | 50.3 / 21.6 | 50.8 / 7.1 |
| G3–G4 | 100 / 92.5 | 47.7 / 20.6 | 47.2 / 24.6 | 45.2 / 9.6 |
| G4–G5 | 100 / 71 | 99.5 / 48.0 | 96.9 / 50.0 | 99.0 / 60.3 |
| G5–G6 | 100 / 84 | 87.2 / 55.1 | 88.8 / 53.6 | 86.6 / 53.1 |
| G6–G7 | 62.5 / 52 | 98.0 / 80.1 | 99.5 / 79.1 | 99.5 / 77.3 |

The largest neural recovery gap is around G2–G4. TVLQR struggled most after G6. Within 160 ms of nominal G7 crossing, the minimum sampled reference clearance beyond the collision radius and safety margin was about 9.1 mm at 100 Hz. This observation alone cannot explain the difference. We retained the reference and limits throughout.

### Independent mixed conditions

Each row counts completed laps out of 200 assigned starts, including early failures. The 1,000-flight total weights conditions equally. It does not estimate their frequency on hardware.

| Assigned event | TVLQR | Original RPM | Recovery imitation | Recovery PPO |
|---|---:|---:|---:|---:|
| Lateral | 181 | 131 | 138 | 128 |
| Vertical | 199 | 163 | 162 | 160 |
| Angular | 199 | 198 | 198 | 194 |
| Lateral gust | 160 | 116 | 113 | 113 |
| Two or three scheduled events | 176 | 90 | 92 | 82 |

## RPM-aware imitation

The [new 32-input policy](motor_il/README.md#rpm-aware-imitation) completed **100/100 held-out launches** in **4.0827 s** on average. Its exact hover-start lap took 4.0705 s. The [four-flight replay](artifacts/four.html) starts with this policy. Switch the second flight to TVLQR to compare directly with its teacher. The two PPO tracks are the earlier frozen controllers. See the [selection and test results](artifacts/rpm_imitation.json).

How much lap speed does a neural controller give up to finish more races when the drone model is slightly wrong? This repository compares controllers on the corrected CrazyRun course. It also includes the offline trajectory planner and the feedback controller that generated the demonstrations.

## Fixed-start motor-level time comparison

The [TVLQR expert](motor_il/README.md#time-varying-lqr-expert) tracks a 4.083 s reference and completed 499 of 500 held-out launches with initial velocity and attitude errors. The model was nominal throughout. The viewer's **First flight** selector switches between this feedback controller and the original frozen imitation network.

Download [the standalone four-flight viewer](artifacts/four.html) and open it locally in a browser. It includes the recorded positions, attitudes, speeds and gate times. Overlay the flights or select **Side by side**. Click a timing row's leg button to pause when the fastest flight reaches that gate. The robustness selector switches between the best validated checkpoint (5,700) and the last saved checkpoint (6,351).

The viewer uses the local training run's frozen imitation and performance checkpoints plus its two robustness snapshots. These were evaluated from the same initial state with no randomization. Each network's motor sequence was replayed through the same simulator as optimal control and checked against the original gate times. With the full training outputs present, run `python -m motor_ppo.four_replay` to regenerate `outputs/ppo_robustness/four.html`. The standalone HTML works without those training files.

From hover at the official start, performance PPO took **5.094193 s**. The earlier regularized search produced a **4.497682 s** lap. With free gate times and a variable number of motor commands, the fastest verified flight took **3.887563 s**. All three cleared the finish frame in the same simulator. PPO took 31.04% longer than this feasible reference. The global optimum is unknown. See the [method and replay instructions](motor_ppo/README.md#fixed-start-motor-optimization) and [crossing times](artifacts/free_time.json).

![Speed throughout the lap and time saved on each leg relative to performance PPO](artifacts/free_time.png)

## Earlier three-controller benchmark

The table uses **100 matched simulation cases per condition** at validation seed 3026. All three policies see the same starts within each condition. The randomized cases also share parameter draws and measurement noise. Each network uses its mean action without PPO exploration noise.

| Controller | Checkpoint | Nominal laps | Mean time | Randomized laps | Mean time |
|---|---:|---:|---:|---:|---:|
| Imitation | 4,000 | 100/100 | 5.195 s | 88/100 | 5.188 s |
| Performance PPO | 4,860 | 100/100 | 5.091 s | 74/100 | 5.084 s |
| Robustness PPO | 5,059 | 100/100 | 5.112 s | 98/100 | 5.105 s |

At **1.25?** the reduced randomization ranges, robustness PPO finished 24 more laps than performance PPO. The nominal speed cost was about 22 ms per lap. Times average successful laps only. The randomized means therefore cover different subsets of cases. The replay compares each leg on the cases where all three reached its endpoint.

These are validation results for one training history. The robustness snapshot also completed 99/100 on a fresh promotion batch at seed 18085. That batch helped decide when to raise noise. The separate final 500-case test per condition is reserved for the end of training. No real-flight transfer claim follows from these runs.

[Machine-readable results](artifacts/summary.json) ? [Checkpoint hashes](artifacts/manifest.json) ? [Four-motor demonstration CSV](artifacts/quintic_motor_controls.csv)

## Run the comparison without retraining

Use Python 3.12 for the simulator. Run the following in PowerShell from the repository root. On Linux or macOS use the matching Python interpreter under `.venv-rl/bin/`.

```powershell
py -3.12 -m venv .venv-rl
.\.venv-rl\Scripts\python.exe -m pip install -r requirements-rl.txt
.\.venv-rl\Scripts\python.exe -m motor_ppo.benchmark
.\.venv-rl\Scripts\python.exe -m motor_ppo.dashboard --run outputs/benchmark --port 8770
```

Open [the local three-policy replay](http://127.0.0.1:8770/three_policy.html). JAX compiles the simulator before the first replay. The benchmark writes its results under `outputs/benchmark/`. The two checkpoint menu choices coincide in this static snapshot. Live training produces separate candidates.

The three columns share one clock. Switch conditions, scrub time, or inspect the same numbered case across the three policies. Green marks a completed flight and red a failed one. The gate table uses interpolated crossing times from 1 ms physics checks. Its signed difference is robustness time minus performance time. A negative value means the robust policy was faster on that leg.

## How the experiment fits together

1. **[Minimum-time planning](PLANNING.md).** CasADi and IPOPT optimize physical segment durations, gate crossing points and polynomial control points. The accepted seven-span quintic B?zier solution takes 3.982 s under the flatness-based planning model. Its C2 joins keep position, velocity and acceleration continuous. Jerk can jump. The solver found a feasible local solution with sampled validation. Global optimality and feasibility under individual motor dynamics remain unproven.
2. **[Expert and imitation learning](motor_il/README.md).** A constrained C4 fit and retiming turn that route into a trackable reference. A geometric controller supplies four thrust commands and achieves a 5.168 s nominal demonstration. Behavior cloning and DAgger turn demonstrations into a neural controller. The starting network comes from an earlier PPO policy, included as an initialization artifact.
3. **[Performance PPO](motor_ppo/README.md#performance-ppo).** PPO fine-tunes the imitation actor on the nominal model to reduce lap time. This stage uses 128 parallel environments. The frozen imitation policy remains available for matched evaluation.
4. **[Robustness PPO](motor_ppo/README.md#robustness-ppo).** Training continues from the selected performance network under varying physics, initial conditions and measurements. The current recipe uses 256 parallel environments. The 100-case evaluation batches remain fixed in size.

The key comparison is between closed-loop policies under identical dynamics. The 3.982 s plan uses a different control model, so the gap to a learned lap cannot be interpreted as a measured optimality gap.

## Course and controls

The vehicle starts at (0, 0, 0.2) m in a Z-up world. Former gate 7 is now G1. The other six follow in their original order. Each 0.50 m square opening is traversed in the forward direction. A 75 mm vehicle radius plus 20 mm safety margin leaves 155 mm either side of the opening centre for the vehicle centre. A centred crossing is optional. The lap clock ends at the G7 plane, and success requires continuing forward until the vehicle clears the frame.

The state contains position, velocity, quaternion, body rates and four rotor speeds. The network commands front-right, back-left, front-left and back-right thrusts in newtons at 100 Hz. The simulator integrates the motor response and rigid body at 1 kHz. See [vehicle parameters](config/quadrotor.yaml), [course](config/environment.yaml) and [geometry provenance](assets/crazyrun/course_v2/provenance.json). The offline geometry derives from [LASER Crazyflie](https://github.com/laser-robotics-research/laser_crazyflie). The original collision STL omitted the final gate. The corrected geometry includes its 216 OBJ triangles. The local raw source cache is excluded.

## Reproduce the workflow

Use separate environments because the planner and learning stacks pin different numerical packages. The planner is optional for the bundled benchmark. See the [planning guide](PLANNING.md) to create the planner environment and run multistart. To regenerate the source path, use a fresh output directory with the expected name.

```powershell
.\.venv\Scripts\python.exe icuas_rui_amit.py --multistart --methods bezier5 --output outputs/corrected_course_multistart
.\.venv-rl\Scripts\python.exe -m motor_il.build_expert
.\.venv-rl\Scripts\python.exe -m motor_il.train --updates 8000
.\.venv-rl\Scripts\python.exe -m motor_ppo.train --config config/ppo_after_imitation.yaml --no-animation
.\.venv-rl\Scripts\python.exe -m motor_ppo.robust_train --config config/ppo_robustness.yaml
```

Run the stages in order. The expert reads a regenerated quintic solution when present and otherwise uses [the bundled solution](artifacts/bezier5_solution.json). A new training run may yield different checkpoints. The current recipe incorporates changes made during the original research. The frozen snapshots provide the direct route to the published comparison. Generated outputs, local environments, credentials and retired experiments stay outside version control.

## Delayed feedback with the frozen RPM imitation policy

Run these three commands from the repository root to compare identical launches, physical parameters and sensor noise across 1,000 trials with a fixed 10 ms observation delay.

```powershell
.\.venv-rl\Scripts\python.exe -m motor_il.robustness_audit --holdout
.\.venv-rl\Scripts\python.exe -m motor_il.robustness_audit --holdout --reserve
.\.venv-rl\Scripts\python.exe -m motor_il.robustness_audit --holdout --reserve --predict
```

The reports are under `outputs/rpm_audit` in `holdout`, `reserve/holdout` and `reserve/predicted/holdout`. They record the checkpoint digest, seeds, disturbance ranges, completion counts, exact binomial intervals, successful lap times and failure counts. Remove `--holdout` to run the corresponding exploratory tests with 500 starts per condition.

The optional 1% reserve caps controller demand and predicted transients at 0.396 N. The simulator still checks delivered thrust against 0.400 N. With `predict_delay=True`, RobustEnvironment propagates a timestamped state and gate index using the last issued motor commands and nominal dynamics. It updates the target if a forward crossing occurs inside the predicted interval. The actor and RPM limiter use that same estimate. The first packet is current at reset.

The test assumes known packet age, accurate RPM telemetry at the sampling instant and immediate command application. It excludes radio command delay, packet loss and variable latency. The default training configuration remains unchanged.

### Mid-flight recovery

Run `.\.venv-rl\Scripts\python.exe -m motor_il.midflight_audit` for the paired impulse experiment. It uses the frozen RPM network, a 1% reserve, 10 ms observation delay, prediction and mild randomization. Each of 200 scenarios runs once without a push and once per combination of six gate intervals and two impulse magnitudes. Within a matched scenario, the launch, physical parameters, measurement noise, push side and wait time are held fixed.

The impulse changes horizontal velocity perpendicular to travel by 0.10 or 0.20 m/s at a control boundary 10–35 ticks after the first sample following the selected gate. No immediate telemetry update reveals it. Success requires finishing the lap under the original constraints. In [the output](outputs/rpm_audit/midflight/results.json), skipped flights never reached the push. Paired losses count unperturbed successes that failed with a push, and paired gains count the reverse. Trials reuse starts across legs, so avoid treating pooled outcomes as independent. This experiment covers isolated impulses only.

### Training with disturbances

The [disturbance experiment](motor_il/disturbance_train.py) starts from the frozen 32-input RPM imitation network. The original weights, TVLQR gains and speed PPO run remain separate. From the repository root with the RL environment installed, use the commands below. To evaluate the published weights directly, run only the loop and the mixed audit. Training writes new candidate weights to `artifacts/disturbance_imitation.msgpack` and `artifacts/disturbance_ppo.msgpack`. Back up those two files before retraining if you want to keep the published candidates.

```powershell
.\.venv-rl\Scripts\python.exe -m motor_il.disturbance_train
foreach ($controller in 'tvlqr','original','imitation','ppo') {
    .\.venv-rl\Scripts\python.exe -m motor_il.midflight_audit --controller $controller --holdout
}
.\.venv-rl\Scripts\python.exe -m motor_il.mixed_audit
.\.venv-rl\Scripts\python.exe -m motor_il.disturbance_report
```

1. **Generate demonstrations.** TVLQR tracks the selected intermediate reference with soft gains, using a trajectory clock and the same delayed state predictor and 1% reserve as the actor. Across 1,024 launches, 952 completed the lap, including 527 with at least one disturbance. Only successful trajectories supplied targets. Of 393,176 state-action examples, 28,186 were within 30 ticks of a disturbance, including the event tick. This selection favors recoveries the expert can already perform.
2. **Fine-tune imitation.** Each minibatch pairs 128 recovery examples labeled by TVLQR with 384 routine examples labeled by the original network. This preserves routine commands while learning corrections. The learning rate is 1e-7. The earlier unanchored experiment at 1e-5 dropped from 47/48 to 10/48 on unpushed validation after 100 updates and was discarded. Both the sampling rule and learning rate changed, so the experiment cannot isolate their individual effects.
3. **Run parallel PPO.** Start a fresh optimizer from the selected new imitation parameters. Use 128 environments, 64 steps per update, two epochs and eight minibatches. The first eight updates fit the critic. The run budgets 96 updates (786,432 transitions). Event strength starts at 50% and can increase by 25 percentage points every 24 updates if validation reaches 47/48 unpushed and 54/72 small-push laps. The multiplier applies to disturbances only. The physical limits and reward stay fixed.
4. **Select candidates.** A fixed validation batch uses 48 unpushed launches and 72 launches per lateral impulse magnitude. Rank trained checkpoints within each stage by meeting 47/48 on unpushed launches, total completions, unpushed completions, then mean successful lap time. These candidates are experimental even if they lose to their predecessors. Evaluation uses the deterministic actor without TVLQR assistance.

The [episode generator](motor_il/disturbances.py) samples 20% nominal, 20% randomized without pushes, 30% single event, 15% multiple events, and 15% multiple events plus randomization. Randomized episodes use the mild physics and sensor ranges in `config/ppo_robustness.yaml` and a 50% chance of one tick of delay. Other episodes have nominal physics and perturbed starts. Multiple events are scheduled on two or three distinct legs. G2–G3 and G3–G4 each have triple sampling weight. A flight can terminate before an event fires.

| Event | Probability per event | Full magnitude |
|---|---:|---|
| Horizontal impulse perpendicular to current velocity | 55% | 0.05–0.20 m/s |
| Vertical impulse | 15% | 0.05–0.15 m/s |
| Angular velocity impulse about one body axis | 15% | 0.10–0.40 rad/s |
| Lateral acceleration in 10 ms increments | 15% | 0.5–2 m/s² for 50–200 ms, ending on gate change if earlier |

Signs are equiprobable. Both holdouts use mild randomization and 10 ms delay. The single horizontal push test excludes launches that ended before the push. The separate [mixed test](motor_il/mixed_audit.py) assigns 200 flights per case and counts early failures in the denominator. The four single-event groups sample legs uniformly. The multiple-event group uses the training leg weights and full disturbance strength. The reports include how many launches experienced at least one event and how many experienced two or more.

All results are simulated. The [report builder](motor_il/disturbance_report.py) checks checkpoint hashes against both evaluations before packaging the results. See `outputs/disturbance` for local training metrics, `outputs/rpm_audit/midflight/holdout` for lateral tests and `outputs/rpm_audit/mixed` for the additional test cases.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_framework.py tests/test_multistart.py tests/test_splines.py
.\.venv-rl\Scripts\python.exe -m pytest -q tests/test_motor_il.py tests/test_motor_ppo.py tests/test_robustness.py tests/test_disturbance.py tests/test_curriculum.py
```

The suites exercise trajectory continuity, numerical validation, worker failures, motor dynamics, gate direction, finish clearance, imitation replay, PPO updates and randomization. The simulation omits drag and rotor gyroscopic inertia. Added latency is opt-in. The randomization ranges are experimental and have not been identified from hardware.
