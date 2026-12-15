"""B：解碼器四個尺度的通道注意力（SE）。殘差形式，初始輸出等於原模型。"""
import torch
import torch.nn as nn


class SE(nn.Module):
    def __init__(self, c, reduction=4):
        super().__init__()
        h = max(c // reduction, 1)
        self.fc1 = nn.Conv2d(c, h, 1)
        self.fc2 = nn.Conv2d(h, c, 1)
        nn.init.zeros_(self.fc2.weight)   # 最後一層為零 → 初始 tanh(0)=0 → 輸出 = x
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        s = x.mean(dim=(2, 3), keepdim=True)          # squeeze：每個通道的平均
        s = self.fc2(torch.relu(self.fc1(s)))         # excitation
        return x * (1 + torch.tanh(s))                # 殘差式加權


def add_se(model, reduction=4):
    """在 DPT 的 scratch.layer1_rn～layer4_rn 輸出後各加一個 SE（進入融合之前）。"""
    head = model.depth_head
    assert not hasattr(head, "se"), "不要重複呼叫 add_se"
    layers = [head.scratch.layer1_rn, head.scratch.layer2_rn,
              head.scratch.layer3_rn, head.scratch.layer4_rn]
    device = next(model.parameters()).device
    head.se = nn.ModuleList([SE(l.out_channels, reduction) for l in layers]).to(device)
    for i, (layer, se) in enumerate(zip(layers, head.se)):
        layer.register_forward_hook(lambda m, inp, out, se=se: se(out))
        print(f"SE -> scratch.layer{i + 1}_rn  channels={layer.out_channels}  reduction={reduction}")
    return model