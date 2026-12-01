@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m src.uci --checkpoint checkpoints\best_model.pt --simulations 400
