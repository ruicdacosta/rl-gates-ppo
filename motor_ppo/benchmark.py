"""Reproduce the published three-policy validation snapshot without training."""
import hashlib
import json
from pathlib import Path
import yaml
from motor_ppo.curriculum import scaled_ranges
from motor_ppo.environment import load_settings
from motor_ppo.train import write_json
from motor_ppo.three_policy_watch import main as export


def main():
    assets = Path('artifacts')
    run = Path('outputs/benchmark')
    run.mkdir(parents=True, exist_ok=True)
    weights = json.loads((assets/'manifest.json').read_text())['weights']
    for name, digest in weights.items():
        if hashlib.sha256((assets/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected checkpoint contents in {name}')
    settings, model = load_settings('config/ppo_after_imitation.yaml')
    plan = yaml.safe_load(Path('config/ppo_robustness.yaml').read_text())
    settings.update(noise_multiplier=1.25, evaluation_seed=3026,
                    robustness_randomization=scaled_ranges(plan['randomization'], 1.25))
    (run/'configuration.yaml').write_text(yaml.safe_dump(dict(ppo=settings, model=model)))
    write_json(run/'frozen_policies.json', {
        key: dict(path=str(assets/name), sha256=weights[name])
        for key, name in [('imitation','imitation.msgpack'),('nominal_ppo','performance.msgpack')]})
    for name in ['latest_policy.msgpack', 'best.msgpack']:
        (run/name).write_bytes((assets/'robust.msgpack').read_bytes())
    export(['--run', str(run), '--once'])
    results = {}
    for condition in ['nominal', 'randomized']:
        data = json.loads((run/f'three_{condition}_best.json').read_text())
        results[condition] = {key: {k: row[k] for k in ['completed','mean_lap_s','checkpoint_update']}
                              for key, row in data['policies'].items()}
    write_json(run/'summary.json', results)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
