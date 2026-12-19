@echo off
set CFG=configs/train/baseline_vits_392.json
python -m training.train --config %CFG% --name B_mem_decoder_only --set owner=\"B\" freeze.mode=\"decoder_only\" train.max_steps=200
python -m training.train --config %CFG% --name B_mem_partial4     --set owner=\"B\" freeze.mode=\"partial\" freeze.trainable_last_blocks=4 train.max_steps=200
echo ALL DONE