@echo off
set CFG=configs/train/baseline_vits_392.json

python -m training.train --config %CFG% --name B_baseline_392_s1 --set owner=\"B\" seed=1
python -m training.train --config %CFG% --name B_lora_r16_s1     --set owner=\"B\" seed=1 lora.enabled=true lora.r=16 lora.alpha=32
python -m training.train --config %CFG% --name B_lora_r32        --set owner=\"B\" lora.enabled=true lora.r=32 lora.alpha=64

python summarize_b.py
echo ALL DONE