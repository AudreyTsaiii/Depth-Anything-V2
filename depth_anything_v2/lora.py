import math
import torch
import torch.nn as nn


class LoRAQKV(nn.Module):
    """包住 DINOv2 Attention 的合併 qkv 層，只對指定的 q / k / v 加低秩修正。"""

    def __init__(self, base: nn.Linear, r=8, alpha=16, targets=("q", "v"), dropout=0.0):
        super().__init__()
        assert base.out_features == 3 * base.in_features
        self.base = base
        self.dim = base.in_features
        self.targets = tuple(targets)
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.ModuleDict({t: nn.Linear(self.dim, r, bias=False) for t in self.targets})
        self.lora_B = nn.ModuleDict({t: nn.Linear(r, self.dim, bias=False) for t in self.targets})
        for t in self.targets:
            nn.init.kaiming_uniform_(self.lora_A[t].weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B[t].weight)   # B 為零，初始輸出才會和原模型相同

    def forward(self, x):
        out = self.base(x)                           # (B, N, 3*dim)，順序是 q | k | v
        parts = dict(zip("qkv", out.chunk(3, dim=-1)))
        h = self.dropout(x)
        for t in self.targets:
            parts[t] = parts[t] + self.lora_B[t](self.lora_A[t](h)) * self.scaling
        return torch.cat([parts["q"], parts["k"], parts["v"]], dim=-1)


def add_lora(model, r=8, alpha=16, targets=("q", "v"), blocks=None, dropout=0.0):
    """model 是已載入官方權重的 DepthAnythingV2。blocks=None 表示全部，否則給 block 編號清單。"""
    encoder = model.pretrained
    assert not any(isinstance(m, LoRAQKV) for m in encoder.modules()), "不要重複呼叫"
    for p in encoder.parameters():
        p.requires_grad = False                      # 編碼器全部凍結，解碼器維持可訓練

    attns = [m for m in encoder.modules() if isinstance(getattr(m, "qkv", None), nn.Linear)]
    for i in (range(len(attns)) if blocks is None else blocks):
        old = attns[i].qkv
        attns[i].qkv = LoRAQKV(old, r, alpha, targets, dropout).to(old.weight.device)
        print(f"LoRA -> block {i}.attn.qkv  targets={targets}  r={r}")
    return model


def count_params(model):
    n = lambda ps: sum(p.numel() for p in ps)
    stats = dict(
        total=n(model.parameters()),
        trainable=n(p for p in model.parameters() if p.requires_grad),
        lora=n(p for k, p in model.named_parameters() if "lora_" in k),
        decoder=n(model.depth_head.parameters()),
    )
    print(" | ".join(f"{k} {v:,}" for k, v in stats.items()))
    return stats


def trainable_state_dict(model):
    """只存 LoRA 和解碼器，檔案小很多。"""
    keep = {k for k, p in model.named_parameters() if p.requires_grad}
    return {k: v for k, v in model.state_dict().items() if k in keep}