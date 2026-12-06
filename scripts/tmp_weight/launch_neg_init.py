"""Prepare 24 sampled-continuation configurations; submit only with --submit."""
import argparse
import itertools
import shlex
import subprocess
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from shape_rl import paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-config', type=Path,
                        help='Optional archived training config; otherwise use project optimizer/data defaults')
    parser.add_argument('--log-path', type=Path, required=True,
                        help='Experiment log or registry with a human-written weight/neg-init entry')
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--time', default='03:00:00')
    parser.add_argument('--queues', default='kempner_rtx:kempner_ydu_lab:nvidia_rtx_pro_6000_blackwell_server_edition')
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    if args.baseline_config:
        base = OmegaConf.load(args.baseline_config)
    else:
        with initialize_config_dir(config_dir=str(paths.ROOT / 'configs'), version_base=None):
            base = compose('train')
        print('# Using project optimizer/data defaults, not a verified copy of the archived run.')
    base.exp = 'weight'
    configs = paths.ROOT / 'configs' / 'weight_runs'
    configs.mkdir(exist_ok=True)
    commands = []
    modes = [('binary', 'exp'), ('signed', 'exp'), ('signed', 'signed_exp'), ('signed', 'direct')]
    for seed, stop, (reward, rule) in itertools.product((2, 3), ('early', 'answer', 'both'), modes):
        name = f'neg-init-sampled8-{reward}-{rule}-{stop}-s{seed}'
        cfg = OmegaConf.create(OmegaConf.to_container(base, resolve=False))
        cfg.exp, cfg.ablation, cfg.seed, cfg.code = 'weight', 'neg-init', seed, None
        cfg.variant = name.removeprefix('neg-init-')
        cfg.output_root, cfg.log_path = str(args.output_root.resolve()), str(args.log_path.resolve())
        cfg.frozen_required = True
        cfg.objective = OmegaConf.create(dict(
            estimator=dict(_target_='shape_rl.chunk_weight.SampledChunkWeight',
                           draws=8, branch_seed=71, reward_mode=reward,
                           rule=rule, stop_mode=stop, early_factor=0.6, answer_factor=1.2),
            dynamic_sampling=None,
            rewards=dict(correctness=dict(_target_='shape_rl.rewards.FirstBoxCorrectness',
                                          model_path=cfg.model.path)),
            trl=OmegaConf.to_container(OmegaConf.merge(OmegaConf.to_container(base.objective.trl, resolve=True), dict(
                loss_type='grpo', scale_rewards='group', mask_truncated_completions=False)), resolve=True)))
        cfg.model.max_new_tokens = 16384
        cfg.train.pop('seed', None)
        cfg.train.update(dict(max_steps=16, num_generations=8, max_completion_length=16384,
                              use_vllm=True, vllm_mode='colocate', vllm_tensor_parallel_size=1,
                              vllm_enable_sleep_mode=False, num_iterations=1))
        cfg.train.gradient_accumulation_steps = paths.accumulation(16, 8, cfg.train.per_device_train_batch_size, 2)
        cfg.train.steps_per_generation = cfg.train.gradient_accumulation_steps
        cfg.budget = dict(max_flops=None, save_every_flops=None)
        if 'data_seed' in cfg.train:
            cfg.train.data_seed = seed
        cfg.pop('reader_identity', None)
        dest = configs / f'{name}.yaml'
        text = '# @package _global_\n' + OmegaConf.to_yaml(cfg, resolve=True)
        if dest.exists() and dest.read_text() != text:
            raise FileExistsError(dest)
        dest.write_text(text)
        command = ['uv', 'run', '--no-sync', 'python', 'cluster/launch.py', 'train',
                   '--config-name', f'weight_runs/{name}', '--gpus', '2', '--time', args.time,
                   '--queues', args.queues]
        commands.append((cfg, command))
        print(shlex.join(command))
    if args.submit:
        for cfg, _ in commands:
            paths.check_logged(cfg.log_path, cfg.exp, cfg.ablation)
        for _, command in commands:
            subprocess.run(command, cwd=paths.ROOT, check=True)


if __name__ == '__main__':
    main()
