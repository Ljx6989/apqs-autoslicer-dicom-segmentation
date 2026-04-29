@echo off
cd /d "%~dp0"
echo ==== Python used ====
where python
python -V
echo ==== Running GUI (show errors) ====
python gui_launcher.py
echo ==== Exit code: %errorlevel% ====
pause
