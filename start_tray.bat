@echo off
cd /d "%~dp0"
for %%I in (python.exe) do set "PY_DIR=%%~dp$PATH:I"
if exist "%PY_DIR%pythonw.exe" (
    start "" "%PY_DIR%pythonw.exe" "%~dp0beatsync_tray.py"
) else (
    start "" pythonw "%~dp0beatsync_tray.py"
)
