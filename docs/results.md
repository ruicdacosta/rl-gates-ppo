# Mid-flight disturbance results

**TVLQR recovered most often.** The new imitation candidate finished five more of 1,000 mixed trials than the original network. That small difference does not establish a reliable improvement. PPO was fastest on successful unpushed laps but lost completions under disturbance. The original RPM policy remains the neural baseline. The [full results](../artifacts/disturbance_results.json) include seeds, checkpoint hashes, selection scores, failure counts for lateral tests and exposure counts for the mixed cases. See [training and reproduction](experiments.md#training-with-disturbances).

Each controller ran 3,600 simulated flights under mild physical and sensor uncertainty, with 10 ms observation delay, nominal state prediction, a 0.396 N controller cap and the same 0.400 N race limit. TVLQR has a trajectory clock and nominal reference. The networks use 32 observations and four independent motor commands. The four controllers share random draws within each test. The [replay](../artifacts/four.html) illustrates nominal flight from hover. It uses no sensor noise, added delay or extra thrust reserve.

| Controller | No push, completed | Mean successful lap | 0.10 m/s lateral | 0.20 m/s lateral | Mixed cases |
|---|---:|---:|---:|---:|---:|
| TVLQR | 200/200 | 4.0833 s | 1125/1200 | 891/1200 | 915/1000 |
| Original RPM imitation | 194/200 | 4.0809 s | 936/1185 | 500/1185 | 698/1000 |
| [Recovery imitation, update 150](../artifacts/disturbance_imitation.msgpack) | 195/200 | 4.0803 s | 928/1185 | 507/1185 | 703/1000 |
| [Recovery PPO, update 48](../artifacts/disturbance_ppo.msgpack) | 194/200 | 4.0786 s | 906/1174 | 436/1174 | 677/1000 |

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
