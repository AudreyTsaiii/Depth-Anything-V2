import glob, cv2, torch
import torch.nn.functional as F
from depth_anything_v2.dpt import DepthAnythingV2
from depth_anything_v2.lora import add_lora, count_params, trainable_state_dict

LORA_ONLY = False          # 第二輪改成 True
SIZE, STEPS = 392, 300
CFG = dict(encoder='vits', features=64, out_channels=[48, 96, 192, 384])
device = 'cuda' if torch.cuda.is_available() else 'cpu'


def load(path):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB) / 255.0
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    img = (img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return torch.from_numpy(img).permute(2, 0, 1).float()


def build():
    m = DepthAnythingV2(**CFG)
    m.load_state_dict(torch.load('checkpoints/depth_anything_v2_vits.pth', map_location='cpu'))
    m.to(device)
    torch.manual_seed(0)
    return add_lora(m, r=8, alpha=16)


paths = sorted(glob.glob('assets/examples/*'))[:4]
x = torch.stack([load(p) for p in paths]).to(device)
# 假目標：由上到下 0 到 5 的漸層，只用來測流程，沒有物理意義
target = torch.linspace(0, 5, SIZE, device=device).view(1, SIZE, 1).expand(len(paths), SIZE, SIZE)

model = build()
if LORA_ONLY:
    for p in model.depth_head.parameters():
        p.requires_grad = False
count_params(model)

groups = [{"params": [p for k, p in model.named_parameters() if "lora_" in k],
           "lr": 1e-3, "weight_decay": 0.0}]
if not LORA_ONLY:
    groups.append({"params": list(model.depth_head.parameters()), "lr": 1e-4})
opt = torch.optim.AdamW(groups)

model.train()
if device == 'cuda':
    torch.cuda.reset_peak_memory_stats()
for step in range(STEPS + 1):
    loss = F.l1_loss(model(x), target)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 50 == 0:
        print(step, round(loss.item(), 4))
if device == 'cuda':
    print("peak MB", round(torch.cuda.max_memory_allocated() / 1024**2))

# 存檔載入來回測試
model.eval()
with torch.no_grad():
    before = model(x)
torch.save(trainable_state_dict(model), 'lora_test.pth')

model2 = build()
missing, unexpected = model2.load_state_dict(torch.load('lora_test.pth', map_location=device), strict=False)
assert not unexpected, unexpected
model2.eval()
with torch.no_grad():
    after = model2(x)
print("roundtrip diff", (before - after).abs().max().item())