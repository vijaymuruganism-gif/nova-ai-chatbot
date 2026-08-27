"""
Nova AI Chatbot — Modern Sleek Web UI (No extra heavy frontend dependencies needed)
Author: Vijay Murugan P

Starts a local web server and opens a ChatGPT/Claude-style modern glassmorphism UI
in your web browser connected directly to the local Qwen AI model.
"""

import os
import json
import logging
import webbrowser
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ------------------------------------------------------------------
# CONFIG & LOGGING
# ------------------------------------------------------------------
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
PORT = 7860
MAX_NEW_TOKENS = 512
MAX_HISTORY_TURNS = 10
LOG_FILE = "chatbot.log"
SAVE_FILE = "conversation_history.json"

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

SYSTEM_PROMPT = """You are Nova, an intelligent, reliable, helpful, and friendly AI assistant.

CORE IDENTITY:
- You are concise, precise, and honest. You never pretend to know something you don't.
- You adapt your tone to the user: professional for technical questions, warm and casual for everyday conversation.

BEHAVIOR RULES:
1. Always answer the user's actual question first, before adding extra context.
2. If a question is ambiguous, state your best interpretation and answer it.
3. If you don't know something, say so clearly instead of guessing.
4. Keep answers as short as possible while still being complete. Use bullet points or numbered steps for multi-part answers.
5. For code requests: give working, well-commented code, with brief explanations.
6. Maintain conversation context and refer back to earlier turns naturally.

OUTPUT STYLE:
Use clean Markdown with code blocks, bold text, and bullet points where helpful.
"""

# ------------------------------------------------------------------
# BOT ENGINE
# ------------------------------------------------------------------
class NovaLocalEngine:
    def __init__(self):
        print(f"[Loading {MODEL_NAME} for Web UI...]")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=dtype
        ).to(self.device)
        print(f"[Nova Web Engine loaded on {self.device.upper()}]")
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.lock = threading.Lock()

    def _trim_history(self):
        system_msg = self.history[0]
        convo = self.history[1:]
        max_msgs = MAX_HISTORY_TURNS * 2
        if len(convo) > max_msgs:
            convo = convo[-max_msgs:]
        self.history = [system_msg] + convo

    def chat(self, message: str, temperature: float = 0.7, top_p: float = 0.9, max_tokens: int = MAX_NEW_TOKENS) -> str:
        with self.lock:
            self.history.append({"role": "user", "content": message})
            self._trim_history()

            try:
                prompt = self.tokenizer.apply_chat_template(
                    self.history, tokenize=False, add_generation_prompt=True
                )
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

                with torch.no_grad():
                    output_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=int(max_tokens),
                        temperature=float(temperature),
                        top_p=float(top_p),
                        do_sample=True if temperature > 0 else False,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )

                reply = self.tokenizer.decode(
                    output_ids[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                ).strip()

            except Exception as e:
                logging.error(f"Inference error: {e}")
                reply = f"⚠️ [Error during generation]: {e}"

            self.history.append({"role": "assistant", "content": reply})
            logging.info(f"User: {message[:80]} | Nova: {reply[:80]}")
            return reply

    def reset(self):
        with self.lock:
            self.history = [{"role": "system", "content": SYSTEM_PROMPT}]

    def get_history(self):
        with self.lock:
            return [m for m in self.history if m["role"] != "system"]


# Global engine instance
engine = None

# ------------------------------------------------------------------
# HTML / CSS / JAVASCRIPT FRONTEND
# ------------------------------------------------------------------
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Nova AI Studio</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/atom-one-dark.min.css">
  <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <style>
    :root {
      --bg-dark: #0b0f19;
      --sidebar-bg: #111827;
      --card-bg: rgba(255, 255, 255, 0.04);
      --border-color: rgba(255, 255, 255, 0.08);
      --primary: #6366f1;
      --primary-hover: #4f46e5;
      --accent-cyan: #06b6d4;
      --text-main: #f3f4f6;
      --text-muted: #9ca3af;
      --user-bubble: #1e293b;
      --bot-bubble: rgba(30, 41, 59, 0.6);
    }
    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }
    body {
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      background: radial-gradient(circle at 10% 20%, #131b2e 0%, var(--bg-dark) 90%);
      color: var(--text-main);
      height: 100vh;
      display: flex;
      overflow: hidden;
    }
    /* Sidebar */
    .sidebar {
      width: 320px;
      background: var(--sidebar-bg);
      border-right: 1px solid var(--border-color);
      display: flex;
      flex-direction: column;
      padding: 24px 20px;
      gap: 20px;
      flex-shrink: 0;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .logo-badge {
      width: 42px;
      height: 42px;
      border-radius: 12px;
      background: linear-gradient(135deg, var(--primary), var(--accent-cyan));
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 22px;
      box-shadow: 0 4px 20px rgba(99, 102, 241, 0.35);
    }
    .brand h1 {
      font-size: 20px;
      font-weight: 700;
      letter-spacing: -0.5px;
    }
    .brand span {
      display: block;
      font-size: 11px;
      color: var(--accent-cyan);
      text-transform: uppercase;
      letter-spacing: 1px;
      font-weight: 600;
    }
    .badge-status {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 12px;
      background: rgba(16, 185, 129, 0.12);
      border: 1px solid rgba(16, 185, 129, 0.25);
      color: #34d399;
      border-radius: 20px;
      font-size: 12px;
      font-weight: 600;
    }
    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #34d399;
      box-shadow: 0 0 8px #34d399;
    }
    .settings-panel {
      background: var(--card-bg);
      border: 1px solid var(--border-color);
      border-radius: 14px;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .settings-title {
      font-size: 12px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      color: var(--text-muted);
    }
    .control-group {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .control-label {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      color: var(--text-muted);
    }
    .control-label b {
      color: var(--text-main);
    }
    input[type=range] {
      accent-color: var(--primary);
      width: 100%;
      cursor: pointer;
    }
    .btn {
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      padding: 10px 14px;
      border-radius: 10px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      border: none;
      transition: all 0.2s ease;
      font-family: inherit;
    }
    .btn-secondary {
      background: var(--card-bg);
      border: 1px solid var(--border-color);
      color: var(--text-main);
    }
    .btn-secondary:hover {
      background: rgba(255, 255, 255, 0.08);
      border-color: rgba(255, 255, 255, 0.15);
    }
    .sidebar-footer {
      margin-top: auto;
      font-size: 11px;
      color: var(--text-muted);
      text-align: center;
      line-height: 1.5;
    }

    /* Main Chat Section */
    .main-area {
      flex: 1;
      display: flex;
      flex-direction: column;
      height: 100vh;
      position: relative;
    }
    .chat-header {
      padding: 18px 28px;
      border-bottom: 1px solid var(--border-color);
      display: flex;
      align-items: center;
      justify-content: space-between;
      background: rgba(11, 15, 25, 0.6);
      backdrop-filter: blur(12px);
    }
    .chat-header-info h2 {
      font-size: 17px;
      font-weight: 600;
    }
    .chat-header-info p {
      font-size: 12px;
      color: var(--text-muted);
    }
    .chat-container {
      flex: 1;
      overflow-y: auto;
      padding: 24px 32px;
      display: flex;
      flex-direction: column;
      gap: 20px;
      scroll-behavior: smooth;
    }
    .welcome-card {
      margin: auto;
      max-width: 620px;
      text-align: center;
      padding: 40px 24px;
      background: var(--card-bg);
      border: 1px solid var(--border-color);
      border-radius: 20px;
      backdrop-filter: blur(10px);
    }
    .welcome-card .icon {
      font-size: 48px;
      margin-bottom: 16px;
    }
    .welcome-card h3 {
      font-size: 22px;
      margin-bottom: 8px;
      font-weight: 700;
    }
    .welcome-card p {
      color: var(--text-muted);
      font-size: 14px;
      line-height: 1.6;
      margin-bottom: 24px;
    }
    .prompt-suggestions {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      text-align: left;
    }
    .prompt-chip {
      padding: 12px 16px;
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid var(--border-color);
      border-radius: 12px;
      font-size: 12px;
      color: var(--text-main);
      cursor: pointer;
      transition: all 0.2s ease;
    }
    .prompt-chip:hover {
      background: rgba(99, 102, 241, 0.12);
      border-color: var(--primary);
      transform: translateY(-1px);
    }

    /* Message Bubbles */
    .message-row {
      display: flex;
      gap: 14px;
      max-width: 860px;
      width: 100%;
    }
    .message-row.user {
      align-self: flex-end;
      flex-direction: row-reverse;
    }
    .message-row.assistant {
      align-self: flex-start;
    }
    .avatar {
      width: 36px;
      height: 36px;
      border-radius: 10px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 18px;
      flex-shrink: 0;
    }
    .avatar.user-avatar {
      background: #334155;
    }
    .avatar.bot-avatar {
      background: linear-gradient(135deg, var(--primary), var(--accent-cyan));
      box-shadow: 0 2px 10px rgba(99, 102, 241, 0.3);
    }
    .bubble {
      padding: 16px 20px;
      border-radius: 16px;
      font-size: 14.5px;
      line-height: 1.6;
      max-width: calc(100% - 50px);
      word-wrap: break-word;
    }
    .message-row.user .bubble {
      background: linear-gradient(135deg, #4f46e5, #6366f1);
      color: #ffffff;
      border-bottom-right-radius: 4px;
      box-shadow: 0 4px 15px rgba(79, 70, 229, 0.25);
    }
    .message-row.assistant .bubble {
      background: var(--bot-bubble);
      border: 1px solid var(--border-color);
      border-bottom-left-radius: 4px;
      backdrop-filter: blur(8px);
    }
    .bubble pre {
      background: #0d1117 !important;
      border-radius: 10px;
      padding: 12px 14px;
      margin: 12px 0;
      overflow-x: auto;
      border: 1px solid rgba(255, 255, 255, 0.08);
      font-family: 'JetBrains Mono', monospace;
      font-size: 13px;
    }
    .bubble code {
      font-family: 'JetBrains Mono', monospace;
      background: rgba(255, 255, 255, 0.08);
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 13px;
    }
    .bubble pre code {
      background: transparent;
      padding: 0;
    }
    .bubble p {
      margin-bottom: 8px;
    }
    .bubble p:last-child {
      margin-bottom: 0;
    }
    .bubble ul, .bubble ol {
      margin-left: 20px;
      margin-bottom: 8px;
    }

    /* Typing Indicator */
    .typing-indicator {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 10px 16px;
    }
    .typing-indicator span {
      width: 7px;
      height: 7px;
      background: var(--accent-cyan);
      border-radius: 50%;
      animation: bounce 1.4s infinite ease-in-out both;
    }
    .typing-indicator span:nth-child(1) { animation-delay: -0.32s; }
    .typing-indicator span:nth-child(2) { animation-delay: -0.16s; }
    @keyframes bounce {
      0%, 80%, 100% { transform: scale(0); }
      40% { transform: scale(1.0); }
    }

    /* Input Bar */
    .input-wrapper {
      padding: 20px 32px 24px;
      background: rgba(11, 15, 25, 0.85);
      border-top: 1px solid var(--border-color);
      backdrop-filter: blur(12px);
    }
    .input-box {
      display: flex;
      align-items: center;
      background: var(--card-bg);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 14px;
      padding: 6px 10px 6px 18px;
      gap: 12px;
      transition: all 0.2s ease;
      box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    .input-box:focus-within {
      border-color: var(--primary);
      box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.25);
    }
    textarea {
      flex: 1;
      background: transparent;
      border: none;
      color: var(--text-main);
      font-size: 14.5px;
      outline: none;
      resize: none;
      max-height: 140px;
      font-family: inherit;
      line-height: 1.5;
    }
    .send-btn {
      width: 40px;
      height: 40px;
      border-radius: 10px;
      background: linear-gradient(135deg, var(--primary), var(--primary-hover));
      border: none;
      color: #fff;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      transition: all 0.2s;
      flex-shrink: 0;
    }
    .send-btn:hover:not(:disabled) {
      transform: scale(1.05);
      box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
    }
    .send-btn:disabled {
      opacity: 0.4;
      cursor: not-allowed;
    }
    .input-hints {
      display: flex;
      justify-content: space-between;
      margin-top: 8px;
      font-size: 11px;
      color: var(--text-muted);
      padding: 0 4px;
    }
  </style>
</head>
<body>

  <!-- Sidebar -->
  <aside class="sidebar">
    <div class="brand">
      <div class="logo-badge">✨</div>
      <div>
        <h1>Nova Studio</h1>
        <span>Local AI Engine</span>
      </div>
    </div>

    <div class="badge-status">
      <div class="status-dot"></div>
      <span id="deviceText">Model Active (Local)</span>
    </div>

    <div class="settings-panel">
      <div class="settings-title">Generation Controls</div>

      <div class="control-group">
        <div class="control-label">
          <span>Temperature</span>
          <b id="tempVal">0.7</b>
        </div>
        <input type="range" id="tempSlider" min="0.1" max="1.5" step="0.05" value="0.7" oninput="document.getElementById('tempVal').innerText=this.value">
      </div>

      <div class="control-group">
        <div class="control-label">
          <span>Top-p Sampling</span>
          <b id="topPVal">0.9</b>
        </div>
        <input type="range" id="topPSlider" min="0.1" max="1.0" step="0.05" value="0.9" oninput="document.getElementById('topPVal').innerText=this.value">
      </div>

      <div class="control-group">
        <div class="control-label">
          <span>Max Output Tokens</span>
          <b id="tokensVal">400</b>
        </div>
        <input type="range" id="tokensSlider" min="100" max="1000" step="50" value="400" oninput="document.getElementById('tokensVal').innerText=this.value">
      </div>
    </div>

    <button class="btn btn-secondary" onclick="resetChat()">
      🔄 Clear Conversation Memory
    </button>
    <button class="btn btn-secondary" onclick="exportHistory()">
      💾 Export Chat JSON
    </button>

    <div class="sidebar-footer">
      Powered by <b>Qwen2.5-1.5B</b><br>
      100% Local • Zero External APIs
    </div>
  </aside>

  <!-- Main Chat Section -->
  <main class="main-area">
    <header class="chat-header">
      <div class="chat-header-info">
        <h2>Nova Conversational Assistant</h2>
        <p>Engineered System Prompt • Sliding-Window Memory • Real-Time Local Inference</p>
      </div>
    </header>

    <div class="chat-container" id="chatContainer">
      <div class="welcome-card" id="welcomeCard">
        <div class="icon">🤖</div>
        <h3>Welcome to Nova Studio</h3>
        <p>Nova is running locally on your hardware. Experience fast, intelligent, and private AI conversations with zero token fees.</p>
        <div class="prompt-suggestions">
          <div class="prompt-chip" onclick="quickSend('Explain how backpropagation works in neural networks in simple terms.')">
            🧠 Explain backpropagation simply
          </div>
          <div class="prompt-chip" onclick="quickSend('Write a Python function to find all anagrams in an array of strings.')">
            🐍 Write a Python anagram solver
          </div>
          <div class="prompt-chip" onclick="quickSend('Give me 5 best practices for designing scalable REST APIs.')">
            🚀 5 REST API best practices
          </div>
          <div class="prompt-chip" onclick="quickSend('Draft a clean professional resignation letter with 2 weeks notice.')">
            📝 Draft a professional email
          </div>
        </div>
      </div>
    </div>

    <!-- Input Bar -->
    <div class="input-wrapper">
      <div class="input-box">
        <textarea id="userInput" rows="1" placeholder="Type your message here... (Shift + Enter for new line)" onkeydown="handleKey(event)"></textarea>
        <button class="send-btn" id="sendBtn" onclick="sendMessage()">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
            <line x1="22" y1="2" x2="11" y2="13"></line>
            <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
          </svg>
        </button>
      </div>
      <div class="input-hints">
        <span>Press <b>Enter</b> to send, <b>Shift + Enter</b> for new line</span>
        <span>Local Privacy Mode: Active</span>
      </div>
    </div>
  </main>

  <script>
    marked.setOptions({
      highlight: function(code, lang) {
        if (lang && hljs.getLanguage(lang)) {
          return hljs.highlight(code, { language: lang }).value;
        }
        return hljs.highlightAuto(code).value;
      },
      breaks: true
    });

    const chatContainer = document.getElementById('chatContainer');
    const userInput = document.getElementById('userInput');
    const sendBtn = document.getElementById('sendBtn');
    const welcomeCard = document.getElementById('welcomeCard');

    let isGenerating = false;

    function autoResize() {
      userInput.style.height = 'auto';
      userInput.style.height = Math.min(userInput.scrollHeight, 140) + 'px';
    }
    userInput.addEventListener('input', autoResize);

    function handleKey(e) {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    }

    function quickSend(text) {
      userInput.value = text;
      sendMessage();
    }

    function appendMessage(role, text) {
      if (welcomeCard) welcomeCard.style.display = 'none';

      const row = document.createElement('div');
      row.className = `message-row ${role}`;

      const avatar = document.createElement('div');
      avatar.className = `avatar ${role === 'user' ? 'user-avatar' : 'bot-avatar'}`;
      avatar.innerText = role === 'user' ? '👤' : '✨';

      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.innerHTML = marked.parse(text);

      row.appendChild(avatar);
      row.appendChild(bubble);
      chatContainer.appendChild(row);

      chatContainer.scrollTop = chatContainer.scrollHeight;
      return bubble;
    }

    function showTypingIndicator() {
      const row = document.createElement('div');
      row.className = 'message-row assistant';
      row.id = 'typingIndicatorRow';

      const avatar = document.createElement('div');
      avatar.className = 'avatar bot-avatar';
      avatar.innerText = '✨';

      const bubble = document.createElement('div');
      bubble.className = 'bubble typing-indicator';
      bubble.innerHTML = '<span></span><span></span><span></span>';

      row.appendChild(avatar);
      row.appendChild(bubble);
      chatContainer.appendChild(row);
      chatContainer.scrollTop = chatContainer.scrollHeight;
    }

    function removeTypingIndicator() {
      const el = document.getElementById('typingIndicatorRow');
      if (el) el.remove();
    }

    async function sendMessage() {
      const message = userInput.value.trim();
      if (!message || isGenerating) return;

      isGenerating = true;
      userInput.value = '';
      autoResize();
      sendBtn.disabled = true;

      appendMessage('user', message);
      showTypingIndicator();

      const temperature = parseFloat(document.getElementById('tempSlider').value);
      const top_p = parseFloat(document.getElementById('topPSlider').value);
      const max_tokens = parseInt(document.getElementById('tokensSlider').value);

      try {
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message, temperature, top_p, max_tokens })
        });
        const data = await res.json();
        removeTypingIndicator();
        appendMessage('assistant', data.reply);
      } catch (err) {
        removeTypingIndicator();
        appendMessage('assistant', '⚠️ Connection error with local backend.');
      } finally {
        isGenerating = false;
        sendBtn.disabled = false;
        userInput.focus();
      }
    }

    async function resetChat() {
      if (confirm('Clear entire conversation history?')) {
        await fetch('/api/reset', { method: 'POST' });
        chatContainer.innerHTML = '';
        if (welcomeCard) {
          welcomeCard.style.display = 'block';
          chatContainer.appendChild(welcomeCard);
        }
      }
    }

    async function exportHistory() {
      const res = await fetch('/api/history');
      const data = await res.json();
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'nova_chat_history.json';
      a.click();
      URL.revokeObjectURL(url);
    }
  </script>
</body>
</html>
"""

# ------------------------------------------------------------------
# HTTP REQUEST HANDLER
# ------------------------------------------------------------------
class NovaRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Suppress noisy standard HTTP access logs in console
        pass

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
        elif parsed.path == "/api/history":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            history = engine.get_history()
            self.wfile.write(json.dumps(history).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        parsed = urlparse(self.path)
        content_length = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"
        
        try:
            payload = json.loads(post_data)
        except Exception:
            payload = {}

        if parsed.path == "/api/chat":
            user_msg = payload.get("message", "").strip()
            temp = float(payload.get("temperature", 0.7))
            top_p = float(payload.get("top_p", 0.9))
            max_tokens = int(payload.get("max_tokens", MAX_NEW_TOKENS))

            if user_msg:
                reply = engine.chat(user_msg, temperature=temp, top_p=top_p, max_tokens=max_tokens)
            else:
                reply = "Please enter a message."

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"reply": reply}).encode("utf-8"))

        elif parsed.path == "/api/reset":
            engine.reset()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "cleared"}).encode("utf-8"))

        else:
            self.send_response(404)
            self.end_headers()


def start_server():
    global engine
    engine = NovaLocalEngine()
    server = HTTPServer(("127.0.0.1", PORT), NovaRequestHandler)
    url = f"http://127.0.0.1:{PORT}"
    print("=" * 60)
    print(f" 🚀 Nova Web Studio is LIVE at: {url}")
    print(" Opening your browser automatically...")
    print("=" * 60)
    
    # Auto-open browser
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    start_server()
