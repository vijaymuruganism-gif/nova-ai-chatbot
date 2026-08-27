"""
Nova AI Chatbot Core Engine
Author: P Vijay Murugan

Provides unified interface for inference, context trimming, RAG enrichment,
and session management.
"""

import os
import json
import logging
from typing import List, Dict, Optional, Tuple
from rag_engine import SimpleVectorStore, DocumentProcessor

LOG_FILE = "chatbot.log"
SAVE_FILE = "conversation_history.json"

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

DEFAULT_SYSTEM_PROMPT = """You are Nova, an intelligent, reliable, and friendly AI assistant.

CORE IDENTITY:
- You are helpful, concise, and honest. You never pretend to know something you don't.
- You adapt your tone to the user: professional for technical questions, warm and casual for everyday conversation.

BEHAVIOR RULES:
1. Always answer the user's actual question first, before adding extra context.
2. If a question is ambiguous, state your best interpretation and answer it.
3. If context documents are provided, prioritize information from the documents and cite the source.
4. If you don't know something, say so clearly instead of guessing.
5. Keep answers as short as possible while still being complete. Use bullet points or numbered steps.
6. For code requests: give working, well-commented code, briefly explained after.
7. Maintain conversation context and refer back to earlier turns naturally.
"""

class ChatbotEngine:
    def __init__(
        self, 
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct", 
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_history_turns: int = 10,
        enable_local_model: bool = True
    ):
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.max_history_turns = max_history_turns
        self.history: List[Dict[str, str]] = [{"role": "system", "content": self.system_prompt}]
        self.vector_store = SimpleVectorStore()
        
        self.tokenizer = None
        self.model = None
        self.device = "cpu"
        self.is_loaded = False

        if enable_local_model:
            self._try_load_model()

    def _try_load_model(self):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            logging.info(f"Attempting to load local model: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if self.device == "cuda" else torch.float32

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=dtype
            ).to(self.device)
            self.is_loaded = True
            logging.info(f"Model loaded successfully on {self.device.upper()}")
        except Exception as e:
            logging.warning(f"Could not load Hugging Face model ({e}). Fallback to simulation/API mode.")
            self.is_loaded = False

    def ingest_document(self, text: str, source_name: str):
        """Indexes a document into the RAG vector store."""
        chunks = DocumentProcessor.chunk_text(text)
        sources = [source_name] * len(chunks)
        self.vector_store.add_documents(chunks, sources)
        logging.info(f"Indexed {len(chunks)} chunks from {source_name}")

    def _trim_history(self):
        """Maintains the system prompt and trims old turns beyond max_history_turns."""
        system_msg = self.history[0]
        convo = self.history[1:]
        max_msgs = self.max_history_turns * 2
        if len(convo) > max_msgs:
            convo = convo[-max_msgs:]
        self.history = [system_msg] + convo

    def generate_response(
        self, 
        user_message: str, 
        temperature: float = 0.7, 
        top_p: float = 0.9,
        max_new_tokens: int = 350
    ) -> Tuple[str, List[Tuple[str, str, float]]]:
        """
        Processes user query, queries RAG store for relevant context, and generates assistant reply.
        Returns: (reply_text, rag_sources)
        """
        # Step 1: Retrieve relevant context from RAG store
        rag_results = self.vector_store.search(user_message, top_k=2)
        augmented_message = user_message

        if rag_results:
            context_block = "\n\n".join(
                [f"[Source: {source} | Relevance: {score:.2f}]\n{chunk}" for chunk, source, score in rag_results]
            )
            augmented_message = (
                f"Use the following reference context if relevant to answer the question:\n"
                f"--- CONTEXT ---\n{context_block}\n--- END CONTEXT ---\n\n"
                f"User Question: {user_message}"
            )

        # Step 2: Record history
        self.history.append({"role": "user", "content": augmented_message})

        # Step 3: Inference
        if self.is_loaded and self.tokenizer and self.model:
            import torch
            try:
                # Trim before generating prompt
                self._trim_history()
                prompt = self.tokenizer.apply_chat_template(
                    self.history, tokenize=False, add_generation_prompt=True
                )
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

                with torch.no_grad():
                    output_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        do_sample=True,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )

                reply = self.tokenizer.decode(
                    output_ids[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                ).strip()
            except Exception as e:
                logging.error(f"Inference error: {e}")
                reply = f"[Inference Error] Failed to generate response: {e}"
        else:
            # Smart Offline Mock Mode for rapid testing
            reply = self._generate_simulated_reply(user_message, rag_results)

        self.history.append({"role": "assistant", "content": reply})
        # Trim history so total length never exceeds 1 + 2*max_history_turns
        self._trim_history()
        logging.info(f"User: {user_message[:50]}... | Bot: {reply[:50]}...")
        return reply, rag_results

    def _generate_simulated_reply(self, user_message: str, rag_results: list) -> str:
        """Lightweight offline assistant fallback for testing without full 3GB weights."""
        if rag_results:
            top_chunk, top_src, _ = rag_results[0]
            return f"Based on the document '{top_src}', here is the relevant information:\n\n> {top_chunk[:250]}..."
        
        lower = user_message.lower()
        if "hello" in lower or "hi" in lower:
            return "Hello! I am Nova, your local AI assistant. How can I help you today?"
        elif "who are you" in lower or "what are you" in lower:
            return "I am Nova, a robust AI assistant engineered by P Vijay Murugan using Python, Transformers, and PyTorch."
        elif "help" in lower:
            return "I can answer questions, summarize text, search uploaded documents, and help with code!"
        else:
            return f"I received your request: '{user_message}'. (Running in Nova Fast-Simulation Mode. Local weights can be enabled by downloading Qwen2.5 weights)."

    def reset_conversation(self):
        self.history = [{"role": "system", "content": self.system_prompt}]
        logging.info("Conversation reset.")

    def export_conversation(self, path: str = SAVE_FILE) -> str:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2, ensure_ascii=False)
        return path
