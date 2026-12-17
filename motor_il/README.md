# Four-motor expert and imitation learning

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
