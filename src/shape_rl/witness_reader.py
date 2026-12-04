"""Frozen exact-token mathematical review with an optional independent worked example."""
import torch

SYSTEM = ('Assess an early mathematical reasoning attempt. Judge the candidate on its mathematical content, '
          'not whether its wording or strategy matches a reference.')
ENDING = ('\n\nIs this a mathematically sound, promising start toward the verified answer? '
          'The candidate is incomplete and may use a different valid strategy. Answer exactly Yes or No.')
SENTINEL = 'CANDIDATE_EXACT_TOKENS_83f017'
WITNESS = 'WITNESS_EXACT_TOKENS_83f017'


def make_query(tokenizer, prompt_ids, prefix_ids, gold, witness_tokens=None, prebox_length=None):
    """Splice original token IDs into the frozen prompt; long work uses its first/last512 tokens."""
    original = tokenizer.decode(prompt_ids, skip_special_tokens=False)
    marker = '<|im_start|>user\n'
    assert original.count(marker) == 1
    problem = original.split(marker, 1)[1].split('<|im_end|>', 1)[0]
    content = f'Problem:\n{problem}\n\nVerified final answer:\n{gold}\n\n'
    pieces = []
    if witness_tokens is None:
        content += 'No independent reference work is provided.\n\n'
    else:
        prebox_length = len(witness_tokens) if prebox_length is None else prebox_length
        content += ('Independent reference work from another attempt that reached the verified answer. '
                    'Its intermediate steps are not independently verified. Use it as context, '
                    'not as a required strategy.\n')
        if prebox_length <= 1024:
            content += '[Complete reasoning before its answer box]\n'+WITNESS+'\n\n'
            pieces = [witness_tokens]
        else:
            content += '[First 512 reasoning tokens]\n'+WITNESS
            content += '\n[Middle reasoning omitted]\n[Last 512 reasoning tokens before its answer box]\n'+WITNESS+'\n\n'
            pieces = [witness_tokens[:512], witness_tokens[-512:]]
    content += f'Candidate early reasoning (exact first {len(prefix_ids)} tokens; incomplete):\n'+SENTINEL+ENDING
    text = tokenizer.apply_chat_template([dict(role='system', content=SYSTEM), dict(role='user', content=content)],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    before, after = text.split(SENTINEL)
    witness_segments = before.split(WITNESS)
    ids = []
    for k, segment in enumerate(witness_segments):
        ids.extend(tokenizer.encode(segment, add_special_tokens=False))
        if k < len(pieces):
            ids.extend(pieces[k])
    offset = len(ids)
    ids.extend(map(int, prefix_ids))
    ids.extend(tokenizer.encode(after, add_special_tokens=False))
    assert len(prefix_ids) > 0 and ids[offset:offset+len(prefix_ids)] == list(prefix_ids)
    return ids, offset


class FrozenWitnessReader:
    """Decode once per unique query and project only its final position to vocabulary logits."""

    def __init__(self, model, verdict_tokens, device):
        from transformers import AutoTokenizer

        self.model_path, self.device = model, device
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.verdict_ids = [verdict_tokens[word][0] for word in ('Yes', 'No')]
        self.base = None
        self.output_parameters = 0

    def _model(self):
        from shape_rl.flops import _no_zero3
        from shape_rl.hidden import load_model

        if self.base is None:
            devices = [self.device] if torch.device(self.device).type == 'cuda' else []
            with torch.random.fork_rng(devices=devices), _no_zero3():
                self.base = load_model(self.model_path, dtype=torch.bfloat16).to(self.device)
            self.base.requires_grad_(False)
            self.output_parameters = self.base.get_output_embeddings().weight.numel()
        return self.base

    @torch.inference_mode()
    def margins(self, queries):
        if not queries:
            return torch.empty(0, device=self.device, dtype=torch.float32)
        model = self._model()
        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.autocast(device_type=torch.device(self.device).type, enabled=False):
                return self._margins(model, queries)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous

    def _margins(self, model, queries):
        decoder = model.get_decoder()
        result = []
        for query in queries:
            ids = torch.tensor([query], device=self.device)
            hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
            logits = model.get_output_embeddings()(hidden).float()
            selected = logits[:, self.verdict_ids].log_softmax(-1)[0]
            result.append(selected[0]-selected[1])
        return torch.stack(result)
