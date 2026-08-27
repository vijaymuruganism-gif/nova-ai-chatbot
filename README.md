# 🤖 Nova — Full-Stack AI Chatbot & RAG Inference Engine

A complete, production-ready, local conversational AI platform built using **Python**, **Hugging Face Transformers**, **PyTorch**, **FastAPI**, and **Streamlit**.

---

## 🌟 Key Capabilities

1. **Local & Privacy-Focused LLM Inference**:
   * Runs `Qwen/Qwen2.5-1.5B-Instruct` locally without external API dependencies.
   * Auto-detects hardware with **CUDA GPU (fp16)** acceleration and seamless **CPU fallback**.
2. **Context Memory Trimming**:
   * Sliding-window algorithm (`MAX_HISTORY_TURNS`) preserves the core system prompt and prevents context overflow errors.
3. **Retrieval-Augmented Generation (RAG)**:
   * Built-in vector similarity search engine (`rag_engine.py`) allows users to upload custom `.txt`, `.md`, or documents to get cited answers.
4. **Multi-Interface Architecture**:
   * **Streamlit Web Studio**: Full visual dashboard with hyperparameter tuning (Temperature, Top-p, Max Tokens), document indexing, and JSON export.
   * **FastAPI Backend**: Full RESTful API with Swagger UI documentation (`/docs`) for easy web and mobile (Flutter) integration.
   * **Interactive CLI**: Fast terminal interface with slash commands (`/reset`, `/save`, `/index`, `/help`, `/exit`).
5. **Containerization & CI/CD**:
   * Ready-to-deploy `Dockerfile` and `docker-compose.yml`.

---

## 📂 Project Structure

```text
nova-ai-chatbot/
├── app.py                   # Streamlit Web Application (Frontend)
├── api.py                   # FastAPI REST API Backend
├── chatbot_core.py          # Unified AI Engine & Memory Manager
├── chatbot_cli.py           # Command-Line Interface Bot
├── rag_engine.py            # Local Vector Store & Document Chunking Engine
├── test_suite.py            # Automated Unit & Integration Tests
├── sample_docs/             # Knowledge base files for RAG testing
│   └── company_faq.md
├── requirements.txt         # Dependencies
├── Dockerfile               # Container build file
├── docker-compose.yml       # Multi-service container orchestration
├── run.ps1                  # Interactive Windows Launcher Menu
└── README.md                # Documentation
```

---

## 🚀 Quickstart Guide

### 1. Installation
```bash
cd nova-ai-chatbot
pip install -r requirements.txt
```

### 2. Launch Options

#### 🌟 Option A: Interactive Launcher (Windows PowerShell)
```powershell
.\run.ps1
```

#### 🌐 Option B: Modern Web UI Studio (Live Streaming & Dark Mode)
```bash
python web_ui.py
```
Access in browser at: `http://127.0.0.1:7860`

#### ⚡ Option C: FastAPI REST API (Swagger UI)
```bash
python api.py
```
Access interactive API documentation at: `http://localhost:8000/docs`

#### 💻 Option D: Terminal CLI Mode
```bash
python chatbot_free_local.py
```

#### 🧪 Option E: Run Automated Tests
```bash
python test_suite.py
```

---

## 🐳 Docker Deployment

To spin up both the Web UI and API services together:
```bash
docker-compose up --build
```
* Web UI: `http://localhost:8501`
* REST API: `http://localhost:8000/docs`

---

## 👨‍💻 Author
**P Vijay Murugan** — AI & Software Engineer | Full-Stack Specialist  
Email: vijaymuruganisin@gmail.com
GitHub: [vijaymuruganism-gif](https://github.com/vijaymuruganism-gif)
