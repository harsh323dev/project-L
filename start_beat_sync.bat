@echo off
cd /d "%~dp0"
python beat_sync_visualizer.py %*
if errorlevel 1 (
    echo.
    echo Visualizer exited with an error. Press any key to close...
    pause >nul
)
