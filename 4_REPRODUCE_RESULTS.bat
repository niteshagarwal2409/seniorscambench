@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
echo ============================================================
echo  REPRODUCE THE MAIN RESULTS from the saved model replies
echo  No API key, no internet, no cost. A few minutes.
echo  Needs your two Ask HALT files, unchanged, in private\ask_halt
echo ============================================================
set SCAMEVAL_CACHE_ONLY=1
python -m scameval ssb-gold --split test --config config_ssb.yaml || goto :fail
python -m scameval ssb-run --split test --config config_ssb.yaml || goto :fail
python -m scameval ssb-evaluate --split test --config config_ssb.yaml || goto :fail
echo.
echo DONE. Open results\ssb\REPORT.md and compare with the delivered numbers.
pause
exit /b 0
:fail
echo.
echo STOPPED - see the message above.
pause
