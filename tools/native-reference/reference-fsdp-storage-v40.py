"""CPU storage/cast/Adam reference. Does not execute CUDA FSDP collectives."""
import json
from pathlib import Path
import torch

net = torch.nn.Parameter(torch.tensor([.30001, -.20003, .1234567], dtype=torch.float32))
vae = torch.tensor([.271828, -.161803], dtype=torch.bfloat16)
optimizer = torch.optim.AdamW([net], lr=1e-4, betas=(.9, .95), eps=1e-6, weight_decay=0)
initial = net.detach().clone()
compute_before = net.detach().to(torch.bfloat16)
net.grad = torch.tensor([.2, -.1, 0], dtype=torch.float32)
optimizer.step()
state = optimizer.state[net]
out = {
    'scope': 'CPU tensor storage, BF16 cast and AdamW; no CUDA/NCCL/FSDP communication equivalence claim',
    'torch': torch.__version__,
    'sourceRevision': 'a3fb34690e157972a9d04244c11b16022c9d6479',
    'profileSource': 'cosmos_framework/model/generator/omni_mot_model.py:_get_master_dtype_and_mp_policy',
    'initial': initial.tolist(), 'gradient': net.grad.tolist(), 'parameters': net.tolist(),
    'firstMoment': state['exp_avg'].tolist(), 'secondMoment': state['exp_avg_sq'].tolist(),
    'computeBefore': compute_before.float().tolist(), 'computeAfter': net.detach().to(torch.bfloat16).float().tolist(),
    'vaeBF16': vae.float().tolist(),
    'optimizerParameterIsMaster': optimizer.param_groups[0]['params'][0] is net,
    'masterElementBytes': net.element_size(), 'momentElementBytes': state['exp_avg'].element_size(),
    'vaeElementBytes': vae.element_size(),
}
target = Path(__file__).resolve().parents[2] / 'docs/fsdp-storage-reference-v40.json'
target.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in out.items() if k in ['torch','parameters','computeBefore','computeAfter','optimizerParameterIsMaster']}))
