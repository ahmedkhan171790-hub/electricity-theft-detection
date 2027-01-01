@echo off
cd /d "%~dp0"
if not exist venv (
  echo First start: installing the libraries. This needs internet and takes some minutes.
  py -m venv venv || python -m venv venv || goto fail
  venv\Scripts\python -m pip install -r requirements.txt || goto fail
)
venv\Scripts\python run_live.py
pause
exit /b
:fail
echo.
echo Setup failed. Install 64-bit Python 3.12 from python.org, delete the venv folder and try again.
pause
