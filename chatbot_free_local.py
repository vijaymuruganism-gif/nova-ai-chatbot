"""
Robust AI Chatbot — Fast Free Local Model (Optimized for Instant CPU & GPU Inference)
Author: Vijay Murugan P
"""

import os
import json
import logging
import sys
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

# Optimize CPU multi-threading
torch.set_num_threads(max(1, os.cpu_count() or 4))

# ------------------------------------------------------------------
# CONFIG (Using 0.5B for fast, responsive answers)
# ------------------------------------------------------------------
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"   # Ultra-lightweight & fast
MAX_NEW_TOKENS = 250
MAX_HISTORY_TURNS = 6
LOG_FILE = "chatbot.log"
SAVE_FILE = "conversation_history.json"

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

SYSTEM_PROMPT = """You are Nova, an intelligent, reliable, and friendly AI assistant.

CORE IDENTITY:
- You are helpful, concise, and direct.
- Keep responses short, accurate, and easy to read.
"""


class RobustLocalChatbot:
    def __init__(self, model_name: str = MODEL_NAME):
        print(f"[Loading fast AI engine ({model_name})...]")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype
        ).to(device)
        self.device = device
        
        device_label = f"🟢 GPU ({torch.cuda.get_device_name(0)})" if device == "cuda" else f"⚡ CPU ({os.cpu_count()} cores active)"
        print(f"[Engine active on {device_label}]")

        self.history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _trim_history(self):
        system_msg = self.history[0]
        convo = self.history[1:]
        max_msgs = MAX_HISTORY_TURNS * 2
        if len(convo) > max_msgs:
            convo = convo[-max_msgs:]
        self.history = [system_msg] + convo

    def send_stream(self, user_message: str):
        self.history.append({"role": "user", "content": user_message})
        self._trim_history()

        try:
            prompt = self.tokenizer.apply_chat_template(
                self.history, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

            print("\nNova: ", end="", flush=True)
            streamer = TextStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)

            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    temperature=0.6,
                    top_p=0.85,
                    do_sample=True,
                    streamer=streamer,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            reply = self.tokenizer.decode(
                output_ids[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            ).strip()

        except Exception as e:
            logging.error(f"Generation error: {e}")
            reply = f"[Error] Something went wrong: {e}"
            print(reply)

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
    print(" 🚀 Nova — Fast Local AI Chatbot")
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

        bot.send_stream(user_input)


if __name__ == "__main__":
    main()
