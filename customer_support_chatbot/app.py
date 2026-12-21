from pathlib import Path
import streamlit as st
from src.chatbot import CustomerSupportBot

BASE_DIR = Path(__file__).parent

st.set_page_config(page_title="AI Customer Support", page_icon="💬", layout="centered")
st.title("💬 AI Customer Support Assistant")
st.caption("A TF-IDF retrieval chatbot for common customer service questions")

@st.cache_resource
def load_bot():
    return CustomerSupportBot(BASE_DIR / "data" / "faq.json", confidence_threshold=0.22)

bot = load_bot()
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! I'm your customer support assistant. Ask me about orders, shipping, returns, payments, or your account."}]

with st.sidebar:
    st.header("About this demo")
    st.write("The assistant retrieves the closest FAQ using TF-IDF and cosine similarity.")
    st.write("Low-confidence questions are flagged for human support.")
    if st.button("Clear conversation"):
        st.session_state.messages = [{"role": "assistant", "content": "Hello! How can I help you today?"}]
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("meta"):
            st.caption(message["meta"])

if prompt := st.chat_input("Type your question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    result = bot.answer(prompt)
    meta = f"Category: {result.category or 'Unresolved'} · Similarity: {result.confidence:.2f}"
    if result.escalated:
        meta += " · Human support recommended"
    with st.chat_message("assistant"):
        st.markdown(result.answer)
        st.caption(meta)
    st.session_state.messages.append({"role": "assistant", "content": result.answer, "meta": meta})
