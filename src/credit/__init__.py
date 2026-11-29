"""Estimate span credit from hidden states as the change in a sampled response's chance of ending correctly."""


def check_reader_args(saved, training=False):
    """Refuse a checkpoint whose saved options this code cannot honour.

    Reading a checkpoint (extraction, scoring, the policy's reader) depends only on the options that change the
    forecast. Resuming its training depends on every option, so training=True also refuses recipes that this
    trainer no longer has."""
    forecast = dict(stream=False, no_stream=False, force_td=False, stream_rank=16, stream_lr=1e-4,
                    stream_prompt=1, stream_cue=0, clip='group', aux_k=0, aux_w=1., aux_rank=16,
                    latent_w=0., latent_dim=64, spr_reach='', coverage=False, chunk_w=0.,
                    chunk_span=256, chunk_stats=None, refs='adapted', spr_beta=2., spr_boundary='one', spr_k=5,
                    largest=False, shift_penalty=0., loss_power=1.)
    retired_training = dict(pair_w=0., pair_span=2048, pair_k=2., centre_momentum=.99, mixed_lengths=False,
                            paired_banks=False, skip_singleton_pairs=False)
    if 'stream' not in saved and 'stream_rank' in saved:
        raise ValueError('unsupported checkpoint option --stream')
    for name, default in {**forecast, **(retired_training if training else {})}.items():
        if saved.get(name, default) != default:
            raise ValueError(f"unsupported checkpoint option --{name.replace('_', '-')}={saved[name]!r}")
    if not training:
        return
    if saved.get('future_horizon', 0) and (saved['future_horizon'] != 512 or saved.get('future_label') != 'mean512'):
        raise ValueError('unsupported checkpoint later-state target; expected horizon 512 and label mean512')
    if saved.get('future_keys', 'answer') not in ('answer', 'ordinary', 'none'):
        raise ValueError(f"unsupported checkpoint option --future-keys={saved['future_keys']!r}")
