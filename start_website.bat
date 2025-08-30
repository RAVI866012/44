@echo off
echo ========================================
echo    SignBridge Web Interface Startup
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8 or higher
    pause
    exit /b 1
)

REM Check if virtual environment exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment
        pause
        exit /b 1
    )
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Install web interface dependencies
echo Installing web interface dependencies...
cd web_interface
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install web interface dependencies
    pause
    exit /b 1
)

REM Install main project dependencies
echo Installing main project dependencies...
cd ..
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install main project dependencies
    pause
    exit /b 1
)

REM Start the web interface
echo.
echo ========================================
echo    Starting SignBridge Web Interface
echo ========================================
echo.
echo The website will be available at:
echo http://localhost:5000
echo.
echo Press Ctrl+C to stop the server
echo.
cd web_interface
python run_website.py

pause
