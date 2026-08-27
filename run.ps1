<#
.SYNOPSIS
    Nova AI Chatbot Launcher Script
#>

Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "     Nova AI Chatbot - Launcher Menu        " -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "1. Launch Interactive Streamlit Web UI"
Write-Host "2. Launch FastAPI REST Backend (/docs)"
Write-Host "3. Launch Command-Line (CLI) Chatbot"
Write-Host "4. Run Test Suite"
Write-Host "5. Exit"
Write-Host "=============================================" -ForegroundColor Cyan

$choice = Read-Host "Enter your selection (1-5)"

switch ($choice) {
    "1" {
        Write-Host "Launching Streamlit Web UI on http://localhost:8501..." -ForegroundColor Green
        streamlit run app.py
    }
    "2" {
        Write-Host "Launching FastAPI REST server on http://localhost:8000 (Swagger docs at /docs)..." -ForegroundColor Green
        uvicorn api:app --reload --port 8000
    }
    "3" {
        Write-Host "Starting CLI chatbot..." -ForegroundColor Green
        python chatbot_cli.py
    }
    "4" {
        Write-Host "Running test suite..." -ForegroundColor Green
        python test_suite.py
    }
    "5" {
        Write-Host "Exiting." -ForegroundColor Yellow
        exit
    }
    Default {
        Write-Host "Invalid option. Exiting." -ForegroundColor Red
    }
}
