"""Isolated check of fla's chunk_gated_delta_rule against transformers' PyTorch reference (branch ssl-diag; engineering;
the whole-model check found large differences). Random inputs shaped like a Qwen3.5-4B linear-attention layer after
transformers' preprocessing (32 heads, key and value dims 128, q and k already repeated to the value heads, log-space
decay g < 0, beta in (0, 1), qk L2 norm in the kernel), float32 and bf16, T = 300 and 2,100 (not multiples of the
chunk). Prints the relative difference of outputs and final states, and of the input gradients.
Usage: python kernel_unit.py
"""
import sys

sys.path.insert(0, "/n/netscratch/kempner_krajan_lab/Lab/kzheng/pyext/fla")
import torch  # noqa: E402
from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: E402
from transformers.models.qwen3_5 import modeling_qwen3_5 as M  # noqa: E402

ref = getattr(M.torch_chunk_gated_delta_rule, "__wrapped__", M.torch_chunk_gated_delta_rule)
print("reference function:", ref.__module__, ref.__name__, "| decorated name:", M.torch_chunk_gated_delta_rule.__name__, flush=True)
rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm())
torch.manual_seed(0)
for dtype in (torch.float32, torch.bfloat16):
    for T in (300, 2100):
        q, k, v = (torch.randn(1, T, 32, 128, device="cuda", dtype=dtype, requires_grad=True) for _ in range(3))
        g = (-torch.rand(1, T, 32, device="cuda") * 0.5).requires_grad_(True)  # log decay, float32 as transformers passes it
        beta = torch.rand(1, T, 32, device="cuda", dtype=dtype).requires_grad_(True)
        outs = {}
        for name, fn in (("ref", ref), ("fla", chunk_gated_delta_rule)):
            o, s = fn(q, k, v, g=g, beta=beta, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
            grads = torch.autograd.grad(o.float().square().sum(), (q, k, v, g, beta))
            outs[name] = (o.detach(), s.detach(), grads)
        (o1, s1, g1), (o2, s2, g2) = outs["ref"], outs["fla"]
        print(f"{str(dtype):>15} T {T}: output {rel(o2, o1):.2e}, final state {rel(s2, s1):.2e}, grads "
              + ", ".join(f"{n} {rel(b, a):.2e}" for n, a, b in zip(("q", "k", "v", "g", "beta"), g1, g2)), flush=True)
