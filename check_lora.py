import torch
from depth_anything_v2.dpt import DepthAnythingV2
from depth_anything_v2.lora import add_lora, count_params

cfg = {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = DepthAnythingV2(**cfg)
model.load_state_dict(torch.load('checkpoints/depth_anything_v2_vits.pth', map_location='cpu'))
model = model.to(device).eval()

x = torch.randn(2, 3, 392, 392, device=device)       # 邊長必須是 14 的倍數
with torch.no_grad():
    ref = model(x)

torch.manual_seed(0)                                 # A 是隨機初始化，要先固定 seed
add_lora(model, r=8, alpha=16, targets=("q", "v"))

# 1. 輸出形狀與初始化等價
with torch.no_grad():
    out = model(x)
print("device", device)
print("shape", tuple(out.shape))
print("max diff", (out - ref).abs().max().item())

# 2. 參數量
count_params(model)

# 3. 梯度只流到該流的地方
model.zero_grad(set_to_none=True)
model(x).mean().backward()                           # 真的做一次反向傳播，才會有梯度
no_grad_decoder = []
for k, p in model.named_parameters():
    if k.startswith("pretrained.") and "lora_" not in k:
        assert p.grad is None, k
    if "lora_B" in k:
        assert p.grad is not None and p.grad.abs().sum() > 0, k
    if k.startswith("depth_head.") and p.grad is None:
        no_grad_decoder.append(k)
print("decoder params without grad:", no_grad_decoder)
print("grad check ok")