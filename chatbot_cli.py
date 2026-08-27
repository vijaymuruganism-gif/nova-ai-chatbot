"""
Nova AI Chatbot — Terminal Command-Line Interface
Author: P Vijay Murugan

Interactive terminal application with slash commands, session export, and RAG document search.
"""

import sys
import json
from chatbot_core import ChatbotEngine

def main():
    print("=" * 55)
    print(" 🤖 Nova AI Chatbot — Terminal Studio")
    print(" Developed by P Vijay Murugan")
    print(" Commands: /help, /reset, /save, /index <filepath>, /exit")
    print("=" * 60)

    # Initialize engine
    bot = ChatbotEngine(enable_local_model=True)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        # Command handling
        if user_input == "/exit":
            print("Session terminated. Goodbye!")
            break
        elif user_input == "/reset":
            bot.reset_conversation()
            print("[✓] Conversation memory cleared.")
            continue
        elif user_input == "/save":
            saved_path = bot.export_conversation()
            print(f"[✓] Conversation history saved to {saved_path}")
            continue
        elif user_input.startswith("/index "):
            file_path = user_input.split(" ", 1)[1].strip()
            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                bot.ingest_document(content, source_name=file_path)
                print(f"[✓] Successfully indexed document: {file_path}")
            except Exception as e:
                print(f"[✗] Failed to index document: {e}")
            continue
        elif user_input == "/help":
            print("\n--- Available Commands ---")
            print("  /reset             : Clear multi-turn memory")
            print("  /save              : Save chat history to JSON")
            print("  /index <filepath>  : Ingest a text document for RAG search")
            print("  /help              : Display this help message")
            print("  /exit              : Exit the program\n")
            continue

        # Standard chat generation
        reply, sources = bot.generate_response(user_input)
        print(f"\nNova: {reply}")
        if sources:
            print("\n[Retrieved Context Sources:]")
            for chunk, source, score in sources:
                print(f"  • {source} (Relevance: {score:.2f})")

if __name__ == "__main__":
    main()
