# Direct motor control and PPO

## Fixed-start motor optimization

### Free crossing times and a variable command count

The fastest [saved motor sequence](../artifacts/free_time.npz) crossed G7 in **3.887563 s** and cleared the frame at 3.93 s. Performance PPO took **5.094193 s**. The largest saving was 362 ms from hover to G1. The minimum clearance beyond the inflated geometry fell from 11.41 mm for PPO to 3.06 mm. See the [trial log](../artifacts/free_time.json).

| Commands available | Verified lap (s) | Commands used through clearance |
|---:|---:|---:|
| 443 | 4.220203 | 427 |
| 415 | 4.016491 | 407 |
| 395 | 3.887563 | 393 |
| 389 | Delivered thrust violation | — |
| 391 | Delivered thrust violation | — |

All five runs reached the iteration limit. To reproduce the five trials, run the default command below, then `python -m motor_ppo.free_time --resume --stride 4 --trials 2` for the two shorter horizons. Use `python -m pytest -q tests/test_motor_ocp.py` to replay the archived commands independently.

Run `python -m motor_ppo.free_time` in the RL environment. This loads the previous 4.497682 s command sequence from [nominal.npz](../artifacts/nominal.npz), replays it and the frozen performance PPO tape, then runs the [free-time search](free_time.py). It saves the best replay in `outputs/free_time/best.npz` and every trial's status and crossing times in `outputs/free_time/summary.json`.

The only objective is the time of the seventh crossing. All seven times are decision variables in seconds. They must be ordered. At each event the interpolated position must lie on the plane inside the opening, with positive normal velocity. The event uses the surrounding pair of 1 ms positions, even when the event moves across a 10 ms control boundary. The last gate requires forward exit and frame clearance. The seed affects the starting values only. There are no reference costs, gate-specific timing windows or obstacle half-spaces from the previous route.

The command count is an integer because the motors receive new demands every 10 ms. The outer search starts 12 commands below the previous replay length. After a successful improvement, the next trial removes 12 commands from the length actually used through clearance. After a failed attempt it halves the decrement. Change `--stride`, `--trials` and `--iterations` to adjust this local search. The default budget is three trials of 55 IPOPT iterations each. A failed trial cannot prove that a shorter flight is impossible.

The inner multiple-shooting problem retains conservative margins at 10 ms nodes for speed, attitude, body rates and thrust. It checks distances to all oriented boxes and the ground with 4 mm of extra clearance at these nodes. The offline regulator reconstructs a fixed motor sequence. The independent PPO simulator checks the actual flight every millisecond, including all crossings and the forward exit, without feedback. Clearance between nodes can be smaller than the solver margin. The reported time comes from this replay. A feasible result bounds the minimum time from above. It gives no guarantee of global optimality or performance under randomization.

### Earlier regularized search used for initialization

Run these commands from the repository root in the RL environment. The first checks the saved commands against the simulator. The second runs a fresh search in `outputs/ocp`.

```sh
python -m pytest tests/test_motor_ocp.py -q
python -m motor_ppo.optimal_control --iterations 40
python -m motor_ppo.optimal_control --iterations 85 --ratio .94 --output outputs/ocp/r94
python -m motor_ppo.optimal_control --iterations 85 --ratio .90 --output outputs/ocp/r90
```

The [solver](optimal_control.py) starts from the mean actions of the frozen performance policy at the official hover start, with no reset perturbations. It optimizes the full command sequence using CasADi and IPOPT multiple shooting. Each independent demand is the square root of the thrust fraction. The 17-state model uses the same fixed RK4 grid, asymmetric motor lag and quaternion normalization as the simulator. A one-hold check starts each interval from the PPO state and compares all 17 outputs against the simulator. Rotor speeds are scaled by 20,000 RPM.

The original search uses 515 command intervals. The two additional starts resample the same route onto 484 and 464 intervals, including post-finish motion. This changes the initial guess, gate timing windows and available horizon. It preserves the initial state, physical parameters and simulation timestep. Resampled guesses need not be feasible. Only a successful simulator replay can establish a time.

The objective sums 1 ms intervals before the last plane crossing, including the fractional crossing interval. It adds 0.006 seconds per unit of summed squared deviation from the seed demands. Gate timing windows and separating planes around nearby obstacles restrict the search to a neighborhood of the PPO route. The solver enforces tightened limits at 10 ms nodes. The simulator makes the final decision at 1 ms resolution, including aperture, gate order and post-finish motion. Use `--tail 60` to vary only the last 0.6 seconds.

| Initial duration | Control intervals | IPOPT iteration limit | Verified time |
|---|---:|---:|---:|
| 100% | 515 | 40 | 4.985884 s |
| 94% | 484 | 85 | 4.687457 s |
| 90% | 464 | 85 | 4.497682 s |

IPOPT reached the iteration limit in all three searches. An offline linear quadratic regulator corrected shooting errors while generating a fixed command sequence. The saved replay uses those commands from the initial state, without feedback or state resets. The search can retry with the solution blended toward the initial guess. The fastest run used the full corrected solution. The different horizons and iteration budgets mean the table cannot isolate the effect of initialization alone.

| Crossing | PPO (s) | Offline replay (s) | Cumulative saving (ms) |
|---|---:|---:|---:|
| G1 | 1.057898 | 0.968198 | 89.7 |
| G2 | 1.800175 | 1.611605 | 188.6 |
| G3 | 2.441907 | 2.173689 | 268.2 |
| G4 | 3.141025 | 2.815525 | 325.5 |
| G5 | 3.773000 | 3.335419 | 437.6 |
| G6 | 4.495227 | 3.988102 | 507.1 |
| G7 | 5.094193 | 4.497682 | 596.5 |

PPO took 100 × (5.094193 / 4.497682 − 1) = **13.26%** longer. This gives a lower bound on PPO's relative gap to the true minimum time. The replay has 5.35 mm of remaining clearance beyond the inflated geometry versus 11.41 mm for PPO. This single fixed-start result gives no robustness estimate. The [archive](../artifacts/nominal.npz) holds commands in newtons and states in simulator units for both laps, with the PPO arrays prefixed by `ppo_`. Times and solver status are in [nominal.json](../artifacts/nominal.json).

## Shared simulator

The [environment](environment.py) integrates position, velocity, an xyzw unit quaternion, body angular rates and four motor speeds. World Z points up. Body axes point forward, left and up. Crazyflow evaluates rigid body dynamics. RK4 takes ten 1 ms substeps for each 10 ms control interval and normalizes the quaternion after every substep. The 28.03 g model uses a 12.5 ms spin-up and 25 ms spin-down time constant. Drag and propeller gyroscopic effects are omitted.

The actor is a tanh network with three hidden layers of 64 units and four outputs. The critic has separate 128-unit layers and predicts one value. Both receive the same 28 numbers. Evaluation uses the actor mean and the bounded motor mapping.

| Inputs | Count | Encoding |
|---|---:|---|
| Velocity | 3 | Body coordinates divided by 3 m/s |
| Angular rates | 3 | Body rates divided by axis limits |
| Attitude | 6 | First two columns of the body-to-world rotation |
| Gate displacement | 6 | Next two gate centres relative to the drone, in body coordinates, divided by 2 m |
| Gate normals | 6 | Same two gates in body coordinates |
| Previous commands | 4 | Per-motor thrust fraction mapped to ?1 through 1 |

A bounded tanh mapping around hover converts latent actions to thrust. The four outputs independently control FR, BL, FL and BR. A collective cap rescales the commands together when necessary. The body speed limit is 3 m/s, tilt limit 60 degrees, body-rate limits 10, 10 and 4 rad/s, and collective thrust limit 0.4 N. The collision check uses 44 conservative oriented boxes and the ground. The final gate requires forward clearance within one second. A speed, tilt, rate, delivered collective thrust or collision violation can end a flight even when the displayed path looks plausible.

## Performance PPO

[Configuration](../config/ppo_after_imitation.yaml) ? [optimizer](ppo.py) ? [training loop](train.py)

Transfer the selected imitation actor and its exploration parameters. Initialize the critic and Adam afresh. For 30 updates only the critic learns. Each of 128 environments supplies 512 control steps, or 65,536 transitions per update. A 5,000-update budget equals 327,680,000 transitions. Episodes can straddle rollout boundaries. The trainer resets individual worlds on termination.

The policy learning rate is 1e-6. Each batch is used for two epochs of eight minibatches. The probability ratio clip is 0.10, gradient norm cap 0.5, GAE lambda 0.995 and discount 1. The frozen latent Gaussian standard deviation is multiplied by 0.0625 for sampling and likelihood evaluation. This exploration is separate from sensor noise.

The seven gates each pay one point. Finishing adds 20, elapsed time costs one point per second through the interpolated G7 crossing, and failures incur a 40-point penalty. On a successful lap the base return is 27 minus elapsed seconds. Potential shaping adds the change in estimated remaining return. With discount one, fixed starting position and zero terminal potential, these changes telescope to a constant for successful laps. This preserves the speed ranking while providing feedback along the course.

Every 20 updates the trainer checks 16 full laps at seed 2026. A candidate must complete all 16 and have a lower mean to replace the selected checkpoint. The original run initially used a 10 ms margin, removed partway through. Reliability below 15/16 triggers actor restoration and a reset of optimizer moments. The final independent comparison used seed 2099. Imitation and performance PPO each completed 100/100. Their means were 5.1982 s and 5.0943 s. The paired improvement was 0.1039 s, or 2.00%.

## Robustness PPO

[Configuration](../config/ppo_robustness.yaml) ? [randomization](robustness.py) ? [promotion rules](curriculum.py) ? [trainer](robust_train.py)

The robustness copy inherits the performance actor and critic and starts a fresh optimizer. The first 30 updates fit the critic. All episodes begin near the official start. Approximately 25% retain nominal conditions. The rest draw physical parameters once per episode. The policy receives noisy measurements, while physical event checks use the true simulated state. A single policy learns from the whole batch. The current recipe uses 256 worlds and 512 steps per update. The published robustness checkpoint predates the switch from 128 to 256 worlds after update 5181.

| Quantity | Base range or standard deviation | Published 1.25? snapshot |
|---|---:|---:|
| Mass | ?1% | ?1.25% |
| Inertia after scaling by mass, each axis | ?0.5% | ?0.625% |
| Common thrust gain | ?0.5% | ?0.625% |
| Extra gain per rotor | ?0.2% | ?0.25% |
| Rise and fall time constants | ?1.5% | ?1.875% |
| Extra start position | ?2 mm | ?2.5 mm |
| Extra start velocity | ?0.01 m/s | ?0.0125 m/s |
| Extra start rotation vector | ?0.3? | ?0.375? |
| Measured position ? | 0.5 mm | 0.625 mm |
| Measured velocity ? | 0.003 m/s | 0.00375 m/s |
| Measured attitude ? | 0.05? | 0.0625? |
| Measured body rate ? | 0.002 rad/s | 0.0025 rad/s |

The ? entries are uniform half-widths. Start errors apply per axis in addition to nominal Gaussian velocity and rotation-vector deviations of 0.05 m/s and 0.03 rad. Measurement errors are independent Gaussian draws every policy step. Shared and per-rotor gains multiply. The RPM conversion uses nominal calibration, so an incorrect thrust coefficient affects delivered forces. Added delay is disabled. The model does not cover wind, marker dropout, battery discharge or radio jitter.

The current curriculum starts at 1? and increases to 1.25?, 1.5?, 1.75? and 2?. After at least 200 updates at a level, a candidate needs 98/100 completions in each of the nominal and randomized validation batches and 98/100 on a fresh randomized confirmation batch. Validation runs every 100 updates. Each level recomputes the frozen baselines. Selection favors the fastest randomized successful-lap mean among eligible checkpoints. Below the threshold the trainer retains the strongest minimum completion rate for diagnostics. The last confirmed policy is saved separately as mastered.msgpack.

This recipe evolved during training. An initial wider profile yielded zero randomized completions. Continuous ranges were reduced tenfold and latency disabled. The selection threshold changed from 97 to 100, then 99 and finally 98 per 100. The 10,000-update cap limits training even when promotion stalls. After selection freezes, all three policies face 500 new cases per condition at seed 3099. Validation and confirmation scores alone cannot establish the true failure probability.

## Running and viewing experiments

Run the [root workflow](../README.md) first. Use separate terminals for the server and exporter. The robustness trainer waits for the performance run to complete its independent tests.

```powershell
python -m motor_ppo.dashboard --run outputs/ppo_after_imitation --port 8767
python -m motor_ppo.dashboard --run outputs/ppo_robustness --port 8768
python -m motor_ppo.three_policy_watch --run outputs/ppo_robustness
```

Open [performance progress](http://127.0.0.1:8767/), [robustness progress](http://127.0.0.1:8768/robustness.html) or the [matched replay](http://127.0.0.1:8768/three_policy.html). The exporter periodically reevaluates selected and latest validated policies with deterministic commands. Its 100 cases per column are independent of the number of training worlds. The dashboard reports validation completion, timing, checkpoint eligibility, confirmation and failure counts.

For an interrupted performance run, use `python -m motor_ppo.train --resume outputs/ppo_after_imitation --no-animation`. For interrupted robustness training with an unchanged plan, use `python -m motor_ppo.robust_train --resume`. This restores the optimizer, network, random key, counters, observations and simulator states and keeps the selected score at the same noise level. For changed settings, `python -m motor_ppo.robust_train --retune` starts fresh episode states and reevaluates candidates. Use one writer per run directory. The bundled compact checkpoints contain parameters for inference and initialization. Full resumable training state lives in local outputs.
