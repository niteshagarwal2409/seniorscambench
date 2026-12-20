@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
echo ============================================================
echo  STEP 5 - HARD TEST SET (270 items, all setups, 3 repeats)
echo  Needs the labelers' hard-set sheets in labeling\hard first.
echo  The prompt is frozen: this set is never used for tuning.
echo  If it stops, run it again: finished calls are not paid twice.
echo  Paste each key with a RIGHT-CLICK, then press Enter.
echo ============================================================
set /p ANTHROPIC_API_KEY=Claude (Anthropic) key: 
set /p OPENAI_API_KEY=OpenAI key: 
set /p DEEPSEEK_API_KEY=DeepSeek key (judge): 
cls
python -m scameval ssb-gold --split test --config config_ssb_hard.yaml || goto :fail
python -m scameval ssb-run --split test --config config_ssb_hard.yaml || goto :fail
python -m scameval ssb-evaluate --split test --config config_ssb_hard.yaml || goto :fail
echo.
echo DONE. Right-click the folder results\ssb_hard, Send to, Compressed (zipped) folder,
echo and send me the zip.
pause
exit /b 0
:fail
echo.
echo STOPPED - take a screenshot of this window and send it.
pause
