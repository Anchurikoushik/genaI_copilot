"""Run with: streamlit run app.py"""
import hashlib
import os

from dotenv import load_dotenv
import streamlit as st

load_dotenv()
from chat import ChatService

st.set_page_config(page_title="Commerce AI Chat", page_icon="💬", layout="centered")
st.title("💬 Commerce AI Chat")
st.caption("Ask about orders, inventory, shipping and returns.")

@st.cache_resource
def base_service():
    return ChatService()

with st.sidebar:
    st.header("Workspace")
    uploads = st.file_uploader("Add reference documents", type=["pdf", "txt", "md"],
                               accept_multiple_files=True,
                               help="Documents are indexed for this chat session.")
    st.caption("Sample policies live in the project’s docs folder.")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

files = [(f.name, f.getvalue()) for f in uploads]
fingerprint = hashlib.sha256()
for name, content in files:
    fingerprint.update(name.encode())
    fingerprint.update(hashlib.sha256(content).digest())
key = fingerprint.hexdigest()
try:
    if files:
        if st.session_state.get("index_key") != key:
            with st.spinner("Indexing documents…"):
                st.session_state.upload_service = ChatService(uploads=files)
                st.session_state.index_key = key
        service = st.session_state.upload_service
    else:
        service = base_service()
        st.session_state.pop("upload_service", None)
        st.session_state.pop("index_key", None)
except Exception as exc:
    st.error(f"Could not initialize the document index: {exc}")
    st.stop()

with st.sidebar:
    st.write("Mode", "OpenAI + LangChain" if service.bound_model else "Offline demo")
    st.caption("Set OPENAI_API_KEY in .env for model-generated answers.")
    st.markdown("**Try asking**")
    for example in ["What is the status of order 1002?", "Which products are in stock?",
                    "What is the return policy?", "Who are the top customers?"]:
        if st.button(example, use_container_width=True):
            st.session_state.pending = example

if "messages" not in st.session_state:
    st.session_state.messages = []

def show_trace(trace):
    if trace:
        with st.expander("Tool calls and results"):
            for entry in trace:
                st.write(entry["tool"])
                st.json(entry)

for item in st.session_state.messages:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        show_trace(item.get("trace", []))

typed = st.chat_input("Ask a question…")
question = typed or st.session_state.pop("pending", None)
if question:
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Looking up information…"):
                result = service.answer(question, history)
            st.markdown(result["answer"])
            show_trace(result["trace"])
            st.session_state.messages.append({"role": "assistant", "content": result["answer"],
                                              "trace": result["trace"]})
        except Exception as exc:
            st.error(f"The request could not be completed: {exc}")
