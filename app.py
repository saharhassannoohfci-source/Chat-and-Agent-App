"""Chat + tool-calling agent in plain Python and Streamlit (no LLM frameworks)."""
import os

import requests
import streamlit as st
from dotenv import load_dotenv

from tools import TOOL_SPECS, run_tool

load_dotenv()
BASE_URL = os.getenv("BASE_URL", "http://localhost:11434/v1").rstrip("/")
API_KEY = os.getenv("API_KEY", "")
MODEL = os.getenv("MODEL", "llama3.1")
MAX_TOOL_ROUNDS = 5
DEFAULT_SYSTEM = "You are a helpful assistant. Use the tools when they help answer accurately."


def call_model(messages, temperature, max_tokens):
    """One request to an OpenAI-compatible /chat/completions endpoint."""
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    payload = {"model": MODEL, "messages": messages, "tools": TOOL_SPECS,
               "temperature": temperature, "max_tokens": max_tokens}
    r = requests.post(f"{BASE_URL}/chat/completions", json=payload, headers=headers, timeout=120)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]


def run_agent(messages, temperature, max_tokens):
    """The tool loop: call model -> run requested tools -> feed results back -> repeat."""
    for _ in range(MAX_TOOL_ROUNDS):
        msg = call_model(messages, temperature, max_tokens)
        tool_calls = msg.get("tool_calls")
        messages.append({"role": "assistant", "content": msg.get("content") or "",
                         **({"tool_calls": tool_calls} if tool_calls else {})})
        if not tool_calls:
            return
        for call in tool_calls:
            fn = call["function"]
            result = run_tool(fn["name"], fn.get("arguments"))
            st.session_state.tool_log.append(f"{fn['name']}({fn.get('arguments')}) -> {result}")
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "name": fn["name"], "content": result})
    messages.append({"role": "assistant", "content": "Sorry, I hit the tool-call limit."})


def new_conversation():
    st.session_state.messages = [{"role": "system", "content": st.session_state.get("system_prompt", DEFAULT_SYSTEM)}]
    st.session_state.tool_log = []


# ---------------- UI ----------------
st.set_page_config(page_title="Agent", page_icon="🤖")
st.title("🤖 Agent")

with st.sidebar:
    st.header("Settings")
    system_prompt = st.text_area("System prompt", DEFAULT_SYSTEM, key="system_prompt", height=150)
    temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
    max_tokens = st.number_input("Max tokens", 16, 8192, 1024, 16)
    st.caption(f"Model: `{MODEL}` @ {BASE_URL}")
    if st.button("New conversation", use_container_width=True):
        new_conversation()
        st.rerun()

if "messages" not in st.session_state:
    new_conversation()

st.session_state.messages[0]["content"] = system_prompt  # sidebar edits apply on the next turn

# Show history (system + tool messages are internal; the model still receives them)
for m in st.session_state.messages:
    if m["role"] in ("user", "assistant") and m.get("content"):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

if st.session_state.tool_log:
    with st.expander(f"Tool calls ({len(st.session_state.tool_log)})"):
        for line in st.session_state.tool_log:
            st.code(line, language=None)

if prompt := st.chat_input("Ask me anything…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.spinner("Thinking…"):
        try:
            run_agent(st.session_state.messages, temperature, int(max_tokens))
        except requests.RequestException as e:
            st.session_state.messages.pop()  # drop the unanswered user turn
            st.error(f"Model request failed: {e}")
            st.stop()
    st.rerun()
