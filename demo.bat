@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run setup.bat first & exit /b 1)
set LLM_BACKEND=extractive
set RETRIEVER=tfidf
start "KnowledgeFlow API" cmd /k .venv\Scripts\python.exe -m uvicorn backend.main:app
ping -n 10 127.0.0.1 >nul
.venv\Scripts\python.exe -m streamlit run frontend/app.py
