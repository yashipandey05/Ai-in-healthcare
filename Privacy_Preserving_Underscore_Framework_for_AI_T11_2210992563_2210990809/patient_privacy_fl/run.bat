@echo off
REM ============================================================
REM  Patient Privacy FL — One-Click Run Script (Windows)
REM ============================================================
echo.
echo ============================================================
echo   Patient Privacy-Preserving ML with Federated Learning
echo ============================================================
echo.

REM Check Python
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not installed or not on PATH.
    echo         Download from: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [1/3] Installing dependencies...
pip install -r requirements.txt --quiet
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

echo [2/3] Running experiment...
echo         This may take 3-5 minutes. Please wait.
echo.
python main.py

echo.
echo [3/3] Experiment complete!
echo.
echo   Results saved in the 'results' folder:
echo     - experiment_results.json
echo     - training_comparison.png
echo     - privacy_utility_tradeoff.png
echo     - data_distribution.png
echo.
echo ============================================================
pause
