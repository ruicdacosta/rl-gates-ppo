# Experiments

Run these commands from the repository root in the environment described in the [README](../README.md).

## Reproduce the published comparison

The four checkpoint files and the course geometry ship with the project. Run the following in PowerShell to execute 14,400 simulated laps. Expect substantially more computation than the bundled replay or the offline file check.

```powershell
foreach ($controller in 'tvlqr','original','imitation','ppo') {
    python -m motor_il.midflight_audit --controller $controller --holdout
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $controller" }
}
python -m motor_il.mixed_audit
python -m motor_il.disturbance_report
```

Compare `outputs/rpm_audit/results.json` with the `holdout` section of the [recorded report](../artifacts/disturbance_results.json). The report builder checks the checkpoint hashes and seeds. Slight numerical differences may affect borderline constraint decisions. See [per-leg results and denominators](results.md).

## Rebuild the planner and teacher

Each stage can run independently from the published inputs. This keeps changes in a local optimization run from silently changing the reference used to train or evaluate a network.

| Command | Inputs and output |
|---|---|
| `python -m motor_ppo.optimal_control` | Starts from the recorded motor commands in `artifacts/nominal.npz` and writes a shooting solution to `outputs/ocp`. |
| `python -m motor_ppo.free_time` | Uses the bundled nominal solution to search for shorter flights with free gate times. See `outputs/free_time/summary.json` and `best.npz`. |
| `python -m motor_il.tracking_reference` | Generates a conservative tracking candidate from `artifacts/free_time.npz` under `outputs/tvlqr`. |
| `python -m motor_il.tracking_reference --intermediate` | Generates the second tracking candidate. Its planning limits are 2.93 m/s, 56° tilt and 0.380 N total thrust, with 8 mm extra clearance. Replay still applies the shared race constraints. |
| `python -m motor_il.tvlqr` | Requires both local tracking candidates. Evaluates these and the published fast reference with different feedback gains. Writes `outputs/tvlqr/expert.npz` and `report.json`. |

The 3.888 s flight is an open-loop reference. The controller used in the benchmark tracks the intermediate flight with soft gains. Compare the candidate scores in [the TVLQR report](../artifacts/tvlqr.json).

## Train the RPM policy and optional speed branch

```powershell
python -m motor_il.recovery
python -m motor_il.rpm_train --protect
python -m motor_il.rpm_pipeline outputs/rpm_il_protected
```

The first command uses the published TVLQR teacher to create full demonstrations and short recovery sequences in `outputs/rpm_il`. The second fits the actor, aggregates labels on learner states and writes checkpoints to `outputs/rpm_il_protected`. It refuses to overwrite an existing best checkpoint. The optional third command checks completion on validation and independent tests before running speed PPO and then randomized PPO. Inspect `pipeline.json` and each stage's `status.json`. This branch is separate from the disturbance PPO experiment below.

The published neural policies take 32 inputs. These are body-frame velocity (3), angular velocity (3), orientation (6), relative positions and normals of two gates (12), prior motor commands (4) and rotor speeds (4). A bounded output maps to each motor's thrust. Simulation uses 12.5 ms rotor acceleration and 25 ms deceleration time constants.

## Delayed feedback with the frozen RPM imitation policy

Run these three commands from the repository root to compare identical launches, physical parameters and sensor noise across 1,000 trials with a fixed 10 ms observation delay.

```powershell
python -m motor_il.robustness_audit --holdout
python -m motor_il.robustness_audit --holdout --reserve
python -m motor_il.robustness_audit --holdout --reserve --predict
```

The reports are under `outputs/rpm_audit` in `holdout`, `reserve/holdout` and `reserve/predicted/holdout`. They record the checkpoint digest, seeds, disturbance ranges, completion counts, exact binomial intervals, successful lap times and failure counts. Remove `--holdout` to run the corresponding exploratory tests with 500 starts per condition.

The optional 1% reserve caps controller demand and predicted transients at 0.396 N. The simulator still checks delivered thrust against 0.400 N. With `predict_delay=True`, RobustEnvironment propagates a timestamped state and gate index using the last issued motor commands and nominal dynamics. It updates the target if a forward crossing occurs inside the predicted interval. The actor and RPM limiter use that same estimate. The first packet is current at reset.

The test assumes known packet age, accurate RPM telemetry at the sampling instant and immediate command application. It excludes radio command delay, packet loss and variable latency. The delay predictor is enabled for both disturbance benchmarks.

### Mid-flight recovery

Run `python -m motor_il.midflight_audit` for the paired impulse experiment. It uses the frozen RPM network, a 1% reserve, 10 ms observation delay, prediction and mild randomization. Each of 200 scenarios runs once without a push and once per combination of six gate intervals and two impulse magnitudes. Within a matched scenario, the launch, physical parameters, measurement noise, push side and wait time are held fixed.

The impulse changes horizontal velocity perpendicular to travel by 0.10 or 0.20 m/s at a control boundary 10–35 ticks after the first sample following the selected gate. No immediate telemetry update reveals it. Success requires finishing the lap under the original constraints. In the local report `outputs/rpm_audit/midflight/results.json`, skipped flights never reached the push. Paired losses count unperturbed successes that failed with a push, and paired gains count the reverse. Trials reuse starts across legs, so avoid treating pooled outcomes as independent. This experiment covers isolated impulses only.

### Training with disturbances

The [disturbance trainer](../motor_il/disturbance_train.py) starts from the published RPM policy. It writes both candidates and their metrics to `outputs/disturbance/`. The `--trained` option evaluates those candidates alongside the original expert and network. Omit that flag everywhere to evaluate the shipped checkpoints. Use a fresh output directory for each independent run.

```powershell
python -m motor_il.disturbance_train
foreach ($controller in 'tvlqr','original','imitation','ppo') {
    python -m motor_il.midflight_audit --controller $controller --holdout --trained
}
python -m motor_il.mixed_audit --trained
python -m motor_il.disturbance_report --trained
```

1. **Generate demonstrations.** TVLQR tracks the selected intermediate reference with soft gains, using a trajectory clock and the same delayed state predictor and 1% reserve as the actor. Across 1,024 launches, 952 completed the lap, including 527 with at least one disturbance. Only successful trajectories supplied targets. Of 393,176 state-action examples, 28,186 were within 30 ticks of a disturbance, including the event tick. This selection favors recoveries the expert can already perform.
2. **Fine-tune imitation.** Each minibatch pairs 128 recovery examples labeled by TVLQR with 384 routine examples labeled by the original network. This preserves routine commands while learning corrections. The learning rate is 1e-7. The earlier unanchored experiment at 1e-5 dropped from 47/48 to 10/48 on unpushed validation after 100 updates and was discarded. Both the sampling rule and learning rate changed, so the experiment cannot isolate their individual effects.
3. **Run parallel PPO.** Start a fresh optimizer from the selected new imitation parameters. Use 128 environments, 64 steps per update, two epochs and eight minibatches. The first eight updates fit the critic. The run budgets 96 updates (786,432 transitions). Event strength starts at 50% and can increase by 25 percentage points every 24 updates if validation reaches 47/48 unpushed and 54/72 small-push laps. The multiplier applies to disturbances only. The physical limits and reward stay fixed.
4. **Select candidates.** A fixed validation batch uses 48 unpushed launches and 72 launches per lateral impulse magnitude. Rank trained checkpoints within each stage by meeting 47/48 on unpushed launches, total completions, unpushed completions, then mean successful lap time. These candidates are experimental even if they lose to their predecessors. Evaluation uses the deterministic actor without TVLQR assistance.

The [episode generator](../motor_il/disturbances.py) samples 20% nominal, 20% randomized without pushes, 30% single event, 15% multiple events, and 15% multiple events plus randomization. Randomized episodes use the mild physics and sensor ranges in `config/ppo_robustness.yaml` and a 50% chance of one tick of delay. Other episodes have nominal physics and perturbed starts. Multiple events are scheduled on two or three distinct legs. G2–G3 and G3–G4 each have triple sampling weight. A flight can terminate before an event fires.

| Event | Probability per event | Full magnitude |
|---|---:|---|
| Horizontal impulse perpendicular to current velocity | 55% | 0.05–0.20 m/s |
| Vertical impulse | 15% | 0.05–0.15 m/s |
| Angular velocity impulse about one body axis | 15% | 0.10–0.40 rad/s |
| Lateral acceleration in 10 ms increments | 15% | 0.5–2 m/s² for 50–200 ms, ending on gate change if earlier |

Signs are equiprobable. Both holdouts use mild randomization and 10 ms delay. The single horizontal push test excludes launches that ended before the push. The separate [mixed test](../motor_il/mixed_audit.py) assigns 200 flights per case and counts early failures in the denominator. The four single-event groups sample legs uniformly. The multiple-event group uses the training leg weights and full disturbance strength. The reports include how many launches experienced at least one event and how many experienced two or more.

All results are simulated. The [report builder](../motor_il/disturbance_report.py) checks checkpoint hashes against both evaluations before packaging the results. The final report is `outputs/rpm_audit/trained_results.json` for local candidates or `outputs/rpm_audit/results.json` for the published set.
