# Nova AI - Frequently Asked Questions (FAQ)

### What is Nova AI?
Nova AI is a robust, privacy-first conversational assistant and local inference engine developed in Python. It supports local execution using Hugging Face Transformers and Qwen2.5 Large Language Models.

### What are the key features?
1. 100% Offline and Private inference with automatic GPU acceleration.
2. Sliding-window context memory management that avoids token overflow.
3. Lightweight RAG (Retrieval-Augmented Generation) document indexing using Vector similarity search.
4. RESTful API integration powered by FastAPI.
5. Interactive Web UI powered by Streamlit.

### How does Nova handle long conversations?
Nova uses a sliding-window memory algorithm. It preserves the primary system prompt and keeps the latest N conversational turns, ensuring responses never blow up the model's context window.

### Who developed Nova AI?
Nova AI was engineered by P Vijay Murugan (vijaymuruganisin@gmail.com) as a showcase of local AI inference, prompt engineering, and full-stack software development.
