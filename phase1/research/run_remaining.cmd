@echo off
rem Resumable queue for the long CPU runs (each script skips seeds it has already saved).
cd /d "%~dp0.."
set N_THREADS=12
echo start %date% %time% >> research\logs\queue.log
python -X utf8 research\stage2_encoder.py finetune --variants types+text text --epochs 4 --setup AZERG/published >> research\logs\stage2_finetune.log 2>&1
echo finetune exit %errorlevel% %date% %time% >> research\logs\queue.log
python -X utf8 research\stage3_ner.py >> research\logs\stage3_ner.log 2>&1
echo ner exit %errorlevel% %date% %time% >> research\logs\queue.log
python -X utf8 research\stage4_e2e.py > research\logs\stage4_e2e.log 2>&1
echo e2e exit %errorlevel% %date% %time% >> research\logs\queue.log
python -X utf8 research\make_results.py >> research\logs\queue.log 2>&1
echo done %date% %time% >> research\logs\queue.log
