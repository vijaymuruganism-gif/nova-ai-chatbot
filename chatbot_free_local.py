"""
Robust AI Chatbot — FREE version using Hugging Face (local, no API key, no cost)
Author: Vijay Murugan P

Runs a small open-source instruction-tuned model locally.
Model: Qwen/Qwen2.5-1.5B-Instruct (good quality/size balance, runs fine on a
laptop GPU like the Victus; falls back to CPU automatically if no GPU).

Features:
- Same "robust" design as the paid version: engineered system prompt,
  multi-turn memory, history trimming, logging, CLI commands.
- 100% free — model runs on your own machine after first download.
"""

import os
import json
import logging
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"   # ~3GB download, free, no login needed
MAX_NEW_TOKENS = 400
MAX_HISTORY_TURNS = 10          # user+assistant pairs kept in context
LOG_FILE = "chatbot.log"
SAVE_FILE = "conversation_history.json"

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

SYSTEM_PROMPT = """You are Nova, an intelligent, reliable, and friendly AI assistant.

CORE IDENTITY:
- You are helpful, concise, and honest. You never pretend to know something you don't.
- You adapt your tone to the user: professional for technical questions, warm and
  casual for everyday conversation.

BEHAVIOR RULES:
1. Always answer the user's actual question first, before adding extra context.
2. If a question is ambiguous, state your best interpretation and answer it,
   rather than only asking for clarification.
3. If you don't know something, say so clearly instead of guessing.
4. Keep answers as short as possible while still being complete. Use bullet
   points or numbered steps for multi-part answers.
5. For code requests: give working, well-commented code, briefly explained after.
6. Never fabricate facts, sources, or statistics.
7. If a request is harmful or unsafe, politely decline and explain why.
8. Maintain conversation context and refer back to earlier turns naturally.

OUTPUT STYLE:
Plain, clear language. Use markdown only when it improves readability.
"""


class RobustLocalChatbot:
    def __init__(self, model_name: str = MODEL_NAME):
        print(f"[Loading {model_name} — first run will download the model, "
              f"this can take a few minutes]")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype
        ).to(device)
        self.device = device
        print(f"[Model loaded on {device.upper()}]")

        self.history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _trim_history(self):
        # keep system prompt + last N turns (2 messages per turn)
        system_msg = self.history[0]
        convo = self.history[1:]
        max_msgs = MAX_HISTORY_TURNS * 2
        if len(convo) > max_msgs:
            convo = convo[-max_msgs:]
        self.history = [system_msg] + convo

    def send(self, user_message: str) -> str:
        self.history.append({"role": "user", "content": user_message})
        self._trim_history()

        try:
            prompt = self.tokenizer.apply_chat_template(
                self.history, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            reply = self.tokenizer.decode(
                output_ids[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            ).strip()

        except Exception as e:
            logging.error(f"Generation error: {e}")
            return f"[Error] Something went wrong: {e}"

        self.history.append({"role": "assistant", "content": reply})
        logging.info(f"User: {user_message} | Bot: {reply[:100]}...")
        return reply

    def reset(self):
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]

    def save_conversation(self, path: str = SAVE_FILE):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2, ensure_ascii=False)
        return path


def main():
    print("=" * 50)
    print(" Nova — Free Local AI Chatbot (Hugging Face)")
    print(" type /help for commands")
    print("=" * 50)

    bot = RobustLocalChatbot()

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input == "/exit":
            print("Goodbye!")
            break
        elif user_input == "/reset":
            bot.reset()
            print("[Conversation memory cleared]")
            continue
        elif user_input == "/save":
            path = bot.save_conversation()
            print(f"[Saved conversation to {path}]")
            continue
        elif user_input == "/help":
            print("Commands: /reset (clear memory), /save (save chat), /exit (quit)")
            continue

        reply = bot.send(user_input)
        print(f"\nNova: {reply}")


if __name__ == "__main__":
    main()
