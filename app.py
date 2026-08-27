"""
Nova AI Chatbot — Full-Featured Streamlit Web UI with RAG Document Search
Author: P Vijay Murugan

Run with:
    streamlit run app.py
"""

import json
import streamlit as st
from chatbot_core import ChatbotEngine, DEFAULT_SYSTEM_PROMPT

st.set_page_config(
    page_title="Nova AI Studio",
    page_icon="🤖",
    layout="wide"
)

# Initialize Session State Engine
if "engine" not in st.session_state:
    st.session_state.engine = ChatbotEngine(enable_local_model=True)

engine: ChatbotEngine = st.session_state.engine

# Sidebar Configuration
with st.sidebar:
    st.title("⚙️ Nova Control Panel")
    st.caption("Privacy-First Local AI Assistant & RAG Engine")

    tab1, tab2 = st.tabs(["🎛️ Settings", "📄 Knowledge Base"])

    with tab1:
        temperature = st.slider("Temperature (Creativity)", 0.1, 1.5, 0.7, 0.05)
        top_p = st.slider("Top-p Sampling", 0.1, 1.0, 0.9, 0.05)
        max_tokens = st.slider("Max Output Tokens", 50, 800, 350, 50)
        
        st.divider()
        device_status = "🟢 GPU (CUDA)" if engine.device == "cuda" else "🟡 CPU"
        st.write(f"**Hardware Device:** {device_status}")
        st.write(f"**Model:** `{engine.model_name.split('/')[-1]}`")
        
        if st.button("🗑️ Reset Chat", use_container_width=True):
            engine.reset_conversation()
            st.rerun()

        if len(engine.history) > 1:
            json_str = json.dumps(engine.history, indent=2)
            st.download_button(
                "💾 Export Chat JSON",
                data=json_str,
                file_name="nova_chat_history.json",
                mime="application/json",
                use_container_width=True
            )

    with tab2:
        st.subheader("Upload Documents for RAG")
        st.markdown("Upload `.txt` or `.md` files to ask questions based on custom data.")
        uploaded_file = st.file_uploader("Choose a file", type=["txt", "md", "csv"])
        
        if uploaded_file is not None:
            text_content = uploaded_file.read().decode("utf-8", errors="ignore")
            if st.button("📥 Index Document", use_container_width=True):
                engine.ingest_document(text_content, source_name=uploaded_file.name)
                st.success(f"Indexed {uploaded_file.name} successfully!")

        st.divider()
        st.write(f"**Indexed Chunks:** `{len(engine.vector_store.documents)}`")
        if st.button("Clear Knowledge Base", use_container_width=True):
            engine.vector_store.clear()
            st.info("Knowledge base cleared.")
            st.rerun()

# Main Chat View
st.title("🤖 Nova AI Chatbot")
st.markdown("Ask anything or query uploaded knowledge base documents.")

# Display Chat Messages (ignoring system prompt)
for msg in engine.history:
    if msg["role"] != "system":
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# User Chat Input
if user_query := st.chat_input("Ask Nova anything..."):
    # Display user query
    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate assistant response
    with st.chat_message("assistant"):
        with st.spinner("Nova is generating response..."):
            reply, sources = engine.generate_response(
                user_message=user_query,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_tokens
            )
            st.markdown(reply)

            # If RAG sources were used, display expandable citation badge
            if sources:
                with st.expander("📚 Retrieved Knowledge Sources"):
                    for chunk, source, score in sources:
                        st.markdown(f"**Source:** `{source}` (Relevance: `{score:.2f}`)")
                        st.caption(f"> {chunk[:200]}...")
