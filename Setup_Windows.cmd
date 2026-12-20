@echo off
setlocal
cd /d "%~dp0"
if exist "head-env\Scripts\python.exe" goto packages
where py >nul 2>nul
if errorlevel 1 goto python
py -3 -m venv head-env
if errorlevel 1 goto error
goto packages
:python
python -m venv head-env
if errorlevel 1 goto error
:packages
"head-env\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto error
"head-env\Scripts\python.exe" -c "import numpy, scipy; from BankaiMH24 import worker; print('Bankai Python ready',numpy.__version__,scipy.__version__)"
if errorlevel 1 goto error
echo Open START_HERE.txt to check your model, mask and rig.
pause
exit /b 0
:error
echo Setup failed. Check your internet connection and 64-bit Python 3.11 to 3.13.
pause
exit /b 1
