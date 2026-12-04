"""Canonical frozen layer-32 later-state reader, with standalone parent extraction."""
import numpy as np
import torch


class FrozenLaterReader:
    def __init__(self, checkpoint, base_model, device):
        from shape_rl.flops import _no_zero3
        from shape_rl.hidden import load_model

        from shape_rl.chunk_reader import Reader

        item = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if (item['layer'], item['mode'], item['early']) != (32, 'fixed', False):
            raise ValueError('Paired control requires the frozen layer32 fixed-query later reader')
        with _no_zero3():
            self.head = Reader(item['width'], item['mode'], item['early']).to(device)
            self.head.load_state_dict(item['state'])
            self.base = load_model(base_model, dtype=torch.bfloat16).to(device)
        self.head.eval().requires_grad_(False)
        self.base.requires_grad_(False)
        self.decoder, self.device = self.base.get_decoder(), device
        projection = np.random.default_rng(41073).normal(size=(2560, 128)).astype(np.float32)
        projection /= np.float32(np.sqrt(128))
        self.projection = torch.tensor(projection, device=device)

    @torch.inference_mode()
    def values(self, pairs):
        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            with torch.autocast(device_type=torch.device(self.device).type, enabled=False):
                torch.backends.cuda.matmul.allow_tf32 = False
                features = [self._features(prompt, response) for prompt, response in pairs]
                torch.backends.cuda.matmul.allow_tf32 = True
                values = self._predict(features)
                lengths = [length for item in features for length in item[2]]
                return values, lengths, sum(item[3] for item in features)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous

    def _predict(self, features):
        values = []
        for start in range(0, len(features), 32):
            batch = features[start:start + 32]
            tokens = torch.cat([item[0] for item in batch])
            parent = torch.stack([item[1] for item in batch])
            sizes = torch.tensor([len(item[0]) for item in batch], device=self.device)
            group = torch.arange(len(batch), device=self.device).repeat_interleave(sizes)
            values.extend(self.head(tokens, group, parent)['score'].tolist())
        return values

    def _features(self, prompt, response):
        ids = torch.tensor([prompt + response], device=self.device)
        parent_end = len(prompt) + 256
        captured = {}

        def parent_hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured['parent'] = (self.decoder.norm(hidden[0, -1]).float() @ self.projection).half()

        def chunk_hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            normalized = self.decoder.norm(hidden[0]).float()
            captured['tokens'] = (normalized[parent_end:] @ self.projection).half()

        for tokens, hook in ((ids[:, :parent_end], parent_hook), (ids, chunk_hook)):
            handle = self.decoder.layers[31].register_forward_hook(hook)
            try:
                self.decoder(input_ids=tokens, use_cache=False)
            finally:
                handle.remove()
        # Bank.batch converts token fp16 to fp32 before dividing; parent division is fp16.
        tokens = captured['tokens'].float() / np.sqrt(20)
        parent = (captured['parent'] / np.sqrt(20)).float()
        head_flops = 2 * sum(p.numel() for p in self.head.parameters()) * len(tokens)
        projection_flops = 2 * 2560 * 128 * (len(tokens) + 1)
        return tokens, parent, [parent_end, ids.numel()], float(head_flops + projection_flops)
