"""Refresh learning figures and best racing GIF while a trainer runs."""
import argparse
import json
from pathlib import Path
import time
from datetime import datetime, timezone
import psutil
from motor_ppo.visualization import animate_rollout, learning_plot


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('outputs/ppo_race'))
    parser.add_argument('--interval',type=float,default=30.)
    args=parser.parse_args(argv)
    last_step=-1;last_gates=-1;last_movie=0.
    while True:
        try:
            state=json.loads((args.run/'status.json').read_text())
            best=json.loads((args.run/'best.json').read_text())
            learning_plot(args.run)
            step=best['steps'];gates=best['report'].get('eval_max_gates',0)
            finished=state['status'] in ('complete','failed','interrupted','budget_exhausted')
            running=psutil.pid_exists(state['pid'])
            if step!=last_step and (gates>last_gates or time.monotonic()-last_movie>180 or finished or not running):
                animate_rollout(args.run)
                last_step,last_gates,last_movie=step,gates,time.monotonic()
                print(f'Animation refreshed: step {step}, validation max gates {gates}/7, full-lap success {best["report"]["eval_success_rate"]:.0%}',flush=True)
            report=dict(updated_at=datetime.now(timezone.utc).isoformat(),trainer_running=running,
                        checkpoint_steps=last_step,max_gates=last_gates,status='complete' if finished else 'watching' if running else 'trainer_stopped')
            temporary=args.run/'visualizer_status.tmp.json';temporary.write_text(json.dumps(report,indent=2));temporary.replace(args.run/'visualizer_status.json')
            if finished:break
            if not running:
                # Permit a checkpoint resume without losing the live visualizer.
                time.sleep(60.)
                state=json.loads((args.run/'status.json').read_text())
                if not psutil.pid_exists(state['pid']):break
        except (FileNotFoundError,json.JSONDecodeError):pass
        except Exception as exc:
            print(f'Visualizer error (training continues): {exc}',flush=True)
        time.sleep(max(1.,args.interval))


if __name__=='__main__':main()
