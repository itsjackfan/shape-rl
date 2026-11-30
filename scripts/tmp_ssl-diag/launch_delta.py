"""Submit the logged delta regression run using the project's queue selection."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from omegaconf import OmegaConf

from shape_rl import paths

sys.path.insert(0, str(paths.ROOT / 'cluster'))
from launch import best_queue, check_frozen, gres, parse_queues


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spr-root', type=Path, required=True)
    parser.add_argument('--config', default='configs/credit/delta.yaml')
    parser.add_argument('--time', default='2-00:00:00')
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    cfg.exp = paths.exp_name()
    paths.guard(cfg)
    check_frozen()
    if paths.run_dir(cfg).exists():
        raise FileExistsError(paths.run_dir(cfg))
    spr_root = args.spr_root.resolve(strict=True)
    for source in ('chunkattr-causal-advantage/paragraphs-2500-n64', 'chunkattr-adv-probe/all-2500'):
        (spr_root / source / 'config.yaml').resolve(strict=True)
    specification = os.environ.get('SHAPE_RL_QUEUES')
    queues = parse_queues(specification) if specification else None
    partition, account, gpu = best_queue(1, False, time=args.time, qs=queues, extra=['--no-requeue'])
    logs = Path(cfg.output_root).resolve() / cfg.exp / 'slurm'
    logs.mkdir(parents=True, exist_ok=True)
    command = ['uv', 'run', '--no-sync', '--env-file', '.env', 'python', '-m', 'credit.delta_train',
               '--config', args.config, '--spr-root', str(spr_root), '--code', paths.code_hash()]
    wrapper = f'cd {shlex.quote(str(paths.ROOT))} && export PYTHONPATH="$PWD/src" && ' + shlex.join(command)
    subprocess.run(['sbatch', f'--partition={partition}', f'--account={account}', *gres(gpu, 1),
                    f'--time={args.time}', '--no-requeue', f'--job-name={cfg.exp}/{cfg.ablation}',
                    f'--output={logs}/{cfg.ablation}-%j.out', '--wrap', wrapper], check=True)


if __name__ == '__main__':
    main()
