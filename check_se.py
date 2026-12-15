"""SE 檢查：初始輸出不變、參數量、學習率分組、梯度流向。走框架的 build_model。"""
import torch
from training.config import load_config
from training.model import build_model, param_groups

CFG = "configs/train/baseline_vits_392.json"
dev = "cuda" if torch.cuda.is_available() else "cpu"

cfg0 = load_config(CFG)
cfg1 = load_config(CFG, ["se.enabled=true", "se.lr=1e-4"])
torch.manual_seed(0); m0 = build_model(cfg0).to(dev).eval()
torch.manual_seed(0); m1 = build_model(cfg1).to(dev).eval()

x = torch.randn(2, 3, 392, 392, device=dev)
with torch.no_grad():
    print("max diff", (m0(x) - m1(x)).abs().max().item())          # 預期 0.0

n_se = sum(p.numel() for k, p in m1.named_parameters() if ".se." in k)
print("se params", n_se)                                          # 預期 8,512

for g in param_groups(m1, cfg1):
    print(f"group {g['name']:8s} lr {g['lr']:.1e}  n {sum(p.numel() for p in g['params']):,}")

m1.train()
m1(x).mean().backward()
for k, p in m1.named_parameters():
    if ".se." in k and "fc2" in k:
        assert p.grad is not None and p.grad.abs().sum() > 0, k  # fc2 有梯度
print("grad check ok")