@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
echo Updating Python packages (needs internet, about a minute the first time)...
pip install -q -r requirements.txt
echo ============================================================
echo  STEP 0 - CHECK THE API KEYS (one tiny test call each, under $0.05)
echo  Paste each key with a RIGHT-CLICK, then press Enter.
echo  Keys: Claude (Anthropic), OpenAI, and DeepSeek (used as the judge).
echo ============================================================
set /p ANTHROPIC_API_KEY=Claude (Anthropic) key: 
set /p OPENAI_API_KEY=OpenAI key: 
set /p DEEPSEEK_API_KEY=DeepSeek key (judge): 
cls
python -m scameval check-keys --config config_ssb.yaml
echo.
echo Take a screenshot of this window.
pause
