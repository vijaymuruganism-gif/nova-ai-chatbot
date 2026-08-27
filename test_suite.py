"""
Test Suite for Nova AI Chatbot
Tests:
- RAG text chunking and similarity search
- Memory sliding-window trimming
- Conversation reset and JSON persistence
"""

import os
import json
from rag_engine import SimpleVectorStore, DocumentProcessor
from chatbot_core import ChatbotEngine

def test_document_chunking():
    sample_text = "Python is a powerful programming language. " * 30
    chunks = DocumentProcessor.chunk_text(sample_text, chunk_size=20, overlap=5)
    assert len(chunks) > 1, "Should create multiple chunks"
    print("[PASS] test_document_chunking")

def test_vector_search():
    store = SimpleVectorStore()
    docs = [
        "Nova is a local AI assistant created with Python and PyTorch.",
        "FastAPI is a modern web framework for building APIs with Python.",
        "PostgreSQL is a powerful open-source object-relational database."
    ]
    sources = ["nova.txt", "fastapi.txt", "postgres.txt"]
    store.add_documents(docs, sources)

    results = store.search("Tell me about Nova AI assistant")
    assert len(results) > 0, "Should return search results"
    top_chunk, top_source, score = results[0]
    assert top_source == "nova.txt", f"Expected nova.txt, got {top_source}"
    assert score > 0, "Score should be positive"
    print("[PASS] test_vector_search")

def test_memory_trimming():
    engine = ChatbotEngine(max_history_turns=2, enable_local_model=False)
    for i in range(5):
        engine.generate_response(f"Message {i}")
    
    # 1 system msg + (2 turns * 2 messages) = 5 max items
    assert len(engine.history) <= 5, f"History length {len(engine.history)} exceeds expected maximum 5"
    print("[PASS] test_memory_trimming")

def test_export_and_reset():
    engine = ChatbotEngine(enable_local_model=False)
    engine.generate_response("Testing persistence")
    export_path = "test_export.json"
    engine.export_conversation(export_path)
    
    assert os.path.exists(export_path), "Export file should exist"
    with open(export_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert len(data) >= 3, "Export should contain system, user, and assistant messages"

    engine.reset_conversation()
    assert len(engine.history) == 1, "History should contain only system prompt after reset"

    if os.path.exists(export_path):
        os.remove(export_path)
    print("[PASS] test_export_and_reset")

if __name__ == "__main__":
    print("Running Nova test suite...")
    test_document_chunking()
    test_vector_search()
    test_memory_trimming()
    test_export_and_reset()
    print("=== All tests passed successfully! ===")
