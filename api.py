"""
Nova AI Chatbot — FastAPI REST Backend
Author: P Vijay Murugan

Provides REST endpoints for integrating Nova with web apps, mobile apps (Flutter), or external services.
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from typing import List, Optional
from chatbot_core import ChatbotEngine

app = FastAPI(
    title="Nova AI Chatbot API",
    description="RESTful API for local conversational AI, RAG document search, and memory management.",
    version="1.0.0"
)

# Initialize engine instance (lazy loading Hugging Face weights)
engine = ChatbotEngine(enable_local_model=False)

class ChatRequest(BaseModel):
    message: str
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    max_tokens: Optional[int] = 350

class ChatResponse(BaseModel):
    reply: str
    sources: List[dict]
    history_turns: int

class ResetResponse(BaseModel):
    status: str
    message: str

@app.get("/")
def root():
    return {
        "service": "Nova AI Chatbot API",
        "status": "Online",
        "device": engine.device,
        "is_model_loaded": engine.is_loaded,
        "docs_url": "/docs"
    }

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    
    reply, sources = engine.generate_response(
        user_message=request.message,
        temperature=request.temperature,
        top_p=request.top_p,
        max_new_tokens=request.max_tokens
    )

    formatted_sources = [
        {"chunk": s[0], "source": s[1], "score": round(s[2], 3)} for s in sources
    ]

    return ChatResponse(
        reply=reply,
        sources=formatted_sources,
        history_turns=len(engine.history) // 2
    )

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        content = await file.read()
        text = content.decode("utf-8", errors="ignore")
        engine.ingest_document(text, source_name=file.filename)
        return {
            "status": "Success",
            "filename": file.filename,
            "total_chunks_in_store": len(engine.vector_store.documents)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process file: {e}")

@app.get("/history")
def get_history():
    return {"history": engine.history}

@app.post("/reset", response_model=ResetResponse)
def reset_conversation():
    engine.reset_conversation()
    return ResetResponse(status="Success", message="Conversation memory has been cleared.")

@app.get("/stats")
def get_stats():
    return {
        "device": engine.device,
        "model": engine.model_name,
        "messages_count": len(engine.history),
        "indexed_documents_count": len(engine.vector_store.sources),
        "vector_vocabulary_size": len(engine.vector_store.vocabulary)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
