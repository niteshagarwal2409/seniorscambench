@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
echo Updating Python packages (needs internet, about a minute the first time)...
pip install -q -r requirements.txt
echo ============================================================
echo  STEP 1 - COST PILOT: 30 development items x 5 setups (hard cap $5)
echo  Paste each key with a RIGHT-CLICK, then press Enter.
echo ============================================================
set /p ANTHROPIC_API_KEY=Claude (Anthropic) key: 
set /p OPENAI_API_KEY=OpenAI key: 
set /p DEEPSEEK_API_KEY=DeepSeek key (judge): 
cls
python -m scameval ssb-split --config config_ssb.yaml || goto :fail
python -m scameval pilot --config config_ssb.yaml || goto :fail
echo.
echo PILOT FINISHED. Take a screenshot of this window and send it.
pause
exit /b 0
:fail
echo.
echo STOPPED - take a screenshot of this window and send it.
pause
