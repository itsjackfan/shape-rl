from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from shape_rl.trainer import ShapeTrainer


@pytest.mark.parametrize("mode", ["sequence_truncate", "token_truncate"])
def test_one_token_refill(mode):
    trainer = object.__new__(ShapeTrainer)
    trainer.accelerator = SimpleNamespace(device="cpu", process_index=0, gather=lambda x: x)
    trainer.num_generations = 2
    trainer.dynamic_sampling = {"max_rounds": 2}
    trainer.vllm_importance_sampling_mode = mode
    trainer._tokenizer = SimpleNamespace(pad_token_id=99)
    trainer._metrics = {"train": defaultdict(list)}

    def rollout(tokens):
        ids = torch.tensor([tokens] * 4)
        mask = torch.ones_like(ids)
        ratio = mask.float() if mode == "token_truncate" else torch.ones(4, 1)
        return dict(prompt_ids=ids, prompt_mask=mask, completion_ids=ids, completion_mask=mask,
                    old_per_token_logps=-mask.float(), advantages=torch.zeros(4), importance_sampling_ratio=ratio)

    first_scores = torch.tensor([1., 0., 0., 0.])
    refill_scores = torch.tensor([0., 0., 0., 1.])
    trainer._fresh_inputs = lambda inputs, round_: inputs
    trainer._score_round = lambda inputs: (rollout([8]), refill_scores, refill_scores)
    batch, scores = trainer._dynamic_sample([{}] * 4, rollout([2, 3, 4]), first_scores, first_scores)

    assert scores.tolist() == [1., 0., 0., 1.]
    assert batch["completion_ids"].tolist() == [[2, 3, 4]] * 2 + [[8, 99, 99]] * 2
    assert batch["prompt_ids"][-1].tolist() == [99, 99, 8]
    assert batch["completion_mask"][-1].tolist() == [1, 0, 0]
    assert batch["old_per_token_logps"][-1].tolist() == [-1, 0, 0]
    assert batch["num_items_in_batch"] == 8
    last_ratio = batch["importance_sampling_ratio"][-1].tolist()
    assert last_ratio == ([1, 0, 0] if mode == "token_truncate" else [1])
