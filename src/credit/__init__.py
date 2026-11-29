"""Estimate span credit from hidden states as the change in a sampled response's chance of ending correctly."""


def check_reader_args(saved):
    """Require cue-reader settings when loading a checkpoint."""
    defaults = dict(stream=False, no_stream=False, force_td=False, stream_rank=16, stream_lr=1e-4,
                    stream_prompt=1, stream_cue=0, clip='group', aux_k=0, aux_w=1., aux_rank=16,
                    latent_w=0., latent_dim=64, spr_reach='', coverage=False, chunk_w=0.,
                    chunk_span=256, chunk_stats=None, pair_w=0., pair_span=2048, pair_k=2.,
                    refs='adapted',
                    spr_beta=2., spr_boundary='one', spr_k=5,
                    largest=False, centre_momentum=.99, shift_penalty=0., mixed_lengths=False, loss_power=1.)
    if 'stream' not in saved and 'stream_rank' in saved:
        raise ValueError('unsupported checkpoint option --stream')
    for name, default in defaults.items():
        if saved.get(name, default) != default:
            raise ValueError(f"unsupported checkpoint option --{name.replace('_', '-')}={saved[name]!r}")
    if saved.get('future_horizon', 0) and (saved['future_horizon'] != 512 or saved.get('future_label') != 'mean512'):
        raise ValueError('unsupported checkpoint later-state target; expected horizon 512 and label mean512')
    if saved.get('future_keys', 'answer') not in ('answer', 'ordinary', 'none'):
        raise ValueError(f"unsupported checkpoint option --future-keys={saved['future_keys']!r}")
