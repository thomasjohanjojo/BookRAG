@echo off
echo ==========================================
echo       STARTING RAGAS EVALUATION
echo ==========================================

:: 1. Start Ollama in the background
echo [1/3] Waking up Ollama local AI server...
taskkill /F /IM ollama.exe > NUL 2>&1
start /MIN ollama serve

:: Wait for 5 seconds to give the server time to boot up
timeout /t 5 /nobreak > NUL

:: 2. Activate the virtual environment
echo [2/3] Activating isolated Python environment...
call .\.venv\Scripts\activate.bat

:: 3. Run the RAGAS evaluation script
echo [3/3] Running RAGAS evaluation suite...
echo.
python RAGAS_evaluation.py

:: 4. Clean up after evaluation finishes
echo.
echo ==========================================
echo Shutting down background AI server...
taskkill /F /IM ollama.exe > NUL 2>&1
echo Evaluation complete!
pause