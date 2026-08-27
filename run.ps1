<#
.SYNOPSIS
    Nova AI Chatbot Launcher Script
#>

Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "     ✨ Nova AI Chatbot - Launcher Menu      " -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "1. 🌐 Launch Modern Web UI Studio (Recommended - opens in browser)"
Write-Host "2. 💻 Launch Free Local CLI Chatbot"
Write-Host "3. ⚡ Launch FastAPI REST Backend (/docs)"
Write-Host "4. 📊 Launch Streamlit Studio (Requires Streamlit)"
Write-Host "5. 🧪 Run Test Suite"
Write-Host "6. ❌ Exit"
Write-Host "=============================================" -ForegroundColor Cyan

$choice = Read-Host "Enter your selection (1-6)"

switch ($choice) {
    "1" {
        Write-Host "Launching Nova Modern Web Studio on http://127.0.0.1:7860..." -ForegroundColor Green
        python web_ui.py
    }
    "2" {
        Write-Host "Starting CLI chatbot..." -ForegroundColor Green
        python chatbot_free_local.py
    }
    "3" {
        Write-Host "Launching FastAPI REST server on http://localhost:8000 (Swagger docs at /docs)..." -ForegroundColor Green
        uvicorn api:app --reload --port 8000
    }
    "4" {
        Write-Host "Launching Streamlit Web UI on http://localhost:8501..." -ForegroundColor Green
        streamlit run app.py
    }
    "5" {
        Write-Host "Running test suite..." -ForegroundColor Green
        python test_suite.py
    }
    "6" {
        Write-Host "Exiting." -ForegroundColor Yellow
        exit
    }
    Default {
        Write-Host "Invalid option. Exiting." -ForegroundColor Red
    }
}
