@echo off
cd /d "%~dp0"
set "OLLAMA_MODELS=E:\Ollama\models"
start "" /min ollama serve
timeout /t 5
python -m streamlit run app.py