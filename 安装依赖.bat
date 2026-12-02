@echo off
title PaperReaper - Setup
cd /d "%~dp0"

echo ============================================================
echo               PaperReaper  first-time setup
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 goto nopy

echo [1/3] Installing Python packages ...
python -m pip install -r engine\requirements.txt
if errorlevel 1 goto pipfail

echo [2/3] Preparing engine\.env ...
if exist engine\.env goto envok
copy engine\.env.example engine\.env >nul
echo [OK] Created engine\.env
echo      Open it and fill LLM_API_KEY with your own DeepSeek key.
:envok

echo [3/3] Checking local OCR (Ollama) ...
where ollama >nul 2>nul
if errorlevel 1 goto noollama
echo [INFO] Pulling OCR model glm-ocr (first time may take a while) ...
ollama pull glm-ocr
goto done

:noollama
echo [WARN] Ollama not found.
echo        Local OCR needs Ollama: https://ollama.com/
echo        Then run:  ollama pull glm-ocr
echo        Or switch the OCR engine to Online + vision key in Settings.

:done
echo.
echo Setup finished. Double-click 启动.bat to start PaperReaper.
pause
exit /b 0

:nopy
echo [ERROR] Python 3.10+ not found. Install Python first and add it to PATH.
pause
exit /b 1

:pipfail
echo [ERROR] pip install failed. Check your network / pip mirror and try again.
pause
exit /b 1
