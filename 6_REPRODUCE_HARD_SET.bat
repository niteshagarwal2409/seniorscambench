@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
echo ============================================================
echo  REPRODUCE THE HARD-SET RESULTS from the saved model replies
echo  No API key, no internet, no cost.
echo ============================================================
set SCAMEVAL_CACHE_ONLY=1
python -m scameval ssb-gold --split test --config config_ssb_hard.yaml || goto :fail
python -m scameval ssb-run --split test --config config_ssb_hard.yaml || goto :fail
python -m scameval ssb-evaluate --split test --config config_ssb_hard.yaml || goto :fail
echo.
echo DONE. Open results\ssb_hard\REPORT.md
pause
exit /b 0
:fail
echo.
echo STOPPED - see the message above.
pause
