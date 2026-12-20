@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
echo ============================================================
echo  STEP 3 - FULL STUDY on the 404 test items (all setups, 3 repeats)
echo  Run this ONLY after the prompt is frozen. Several hours.
echo  If the window closes or the internet drops, just run it again:
echo  finished calls are cached and are not paid twice.
echo  Paste each key with a RIGHT-CLICK, then press Enter.
echo ============================================================
set /p ANTHROPIC_API_KEY=Claude (Anthropic) key: 
set /p OPENAI_API_KEY=OpenAI key: 
set /p DEEPSEEK_API_KEY=DeepSeek key (judge): 
cls
python -m scameval ssb-gold --split test --config config_ssb.yaml || goto :fail
python -m scameval ssb-run --split test --config config_ssb.yaml || goto :fail
python -m scameval ssb-evaluate --split test --config config_ssb.yaml || goto :fail
python -m scameval judge-sheet --split test --config config_ssb.yaml || goto :fail
echo.
echo DONE. Right-click the folder results\ssb, Send to, Compressed (zipped) folder,
echo and send me the zip.
pause
exit /b 0
:fail
echo.
echo STOPPED - take a screenshot of this window and send it.
pause
