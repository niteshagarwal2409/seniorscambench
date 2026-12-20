@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
echo ============================================================
echo  STEP 2 - PROMPT TUNING ROUND on the 136 development items
echo  Claude only: new prompt and current Ask HALT prompt, 1 repeat.
echo  Run this once per round, after you copy in the prompt I send.
echo  Paste the key with a RIGHT-CLICK, then press Enter.
echo ============================================================
set /p ANTHROPIC_API_KEY=Claude (Anthropic) key: 
cls
python -m scameval ssb-gold --split dev --config config_ssb.yaml || goto :fail
python -m scameval ssb-run --split dev --setup improved__sonnet,ask_halt__sonnet --repeats 1 --config config_ssb.yaml || goto :fail
echo.
echo ROUND FINISHED. Take a screenshot of this window, then
echo right-click the folder results\ssb\predictions\dev, Send to, Compressed (zipped) folder,
echo and send me the screenshot and the zip.
pause
exit /b 0
:fail
echo.
echo STOPPED - take a screenshot of this window and send it.
pause
