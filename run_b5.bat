@echo off
set CFG=configs/train/baseline_vits_392.json

echo 等待 B_lora_r16_se 完成...
:wait
if exist outputs\B_lora_r16_se\summary.json goto run
timeout /t 300 /nobreak >nul
goto wait

:run
echo B_lora_r16_se 已完成，開始學習率掃描
python -m training.train --config %CFG% --name B_lora_r16_lr5e-5  --set owner=\"B\" lora.enabled=true lora.r=16 lora.alpha=32 lora.lr=5e-5
python -m training.train --config %CFG% --name B_lora_r16_lr25e-6 --set owner=\"B\" lora.enabled=true lora.r=16 lora.alpha=32 lora.lr=2.5e-5
python summarize_b.py
python plot_b.py
echo ALL DONE