@echo off
set CFG=configs/train/baseline_vits_392.json
echo 等待 B_lora_b8_11 完成...
:wait
if exist outputs\B_lora_b8_11\summary.json goto go
timeout /t 300 /nobreak >nul
goto wait
:go
python -m training.train --config %CFG% --name B_se      --set owner=\"B\" se.enabled=true se.lr=1e-4
python -m training.train --config %CFG% --name B_lora_se --set owner=\"B\" lora.enabled=true se.enabled=true se.lr=1e-4
python summarize_b.py
echo ALL DONE