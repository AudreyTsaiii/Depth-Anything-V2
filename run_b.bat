@echo off
set CFG=configs/train/baseline_vits_392.json

python -m training.train --config %CFG% --name B_baseline_392 --set owner=\"B\"
python -m training.train --config %CFG% --name B_lora_r8     --set owner=\"B\" lora.enabled=true
python -m training.train --config %CFG% --name B_lora_r4     --set owner=\"B\" lora.enabled=true lora.r=4 lora.alpha=8
python -m training.train --config %CFG% --name B_lora_r16    --set owner=\"B\" lora.enabled=true lora.r=16 lora.alpha=32
python -m training.train --config %CFG% --name B_lora_qkv    --set owner=\"B\" lora.enabled=true lora.targets=[\"q\",\"k\",\"v\"]
python -m training.train --config %CFG% --name B_lora_b6_11  --set owner=\"B\" lora.enabled=true lora.blocks=[6,7,8,9,10,11]
python -m training.train --config %CFG% --name B_lora_b8_11  --set owner=\"B\" lora.enabled=true lora.blocks=[8,9,10,11]

echo ALL DONE