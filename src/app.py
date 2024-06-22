"""
Streamlit UI for the LangGraph Therapy Agent.
Run with: streamlit run src/app.py
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.nodes.intake import INTAKE_GREETING
from src.state import TherapyState

st.set_page_config(
    page_title="LangGraph Therapy Agent",
    page_icon="🌿",
    layout="centered",
)

st.title("🌿 LangGraph Therapy Agent")
st.caption("A stateful CBT-guided support agent. Not a replacement for professional therapy.")

with st.expander("ℹ️ How this agent works"):
    st.markdown("""
**Agent Graph:**
```
[START] → [Intake] → [Emotion Classifier]
                           ↓              ↓
               [CBT Response Node]   [Crisis Node ⚠️]
                           ↓
               [Session Summary] → [END]
```

**Emotion classification** uses `j-hartmann/emotion-english-distilroberta-base` (HuggingFace, runs locally).

**CBT technique selection** is evidence-based: Behavioral Activation (sadness), Grounding (fear), Cognitive Restructuring (anger), etc.

**Crisis detection** is keyword-based and bypasses the LLM entirely — hardcoded safe response only.
    """)

# ── Session state ─────────────────────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
    st.session_state.user_id = str(uuid.uuid4())[:8]
    st.session_state.messages = []
    st.session_state.run_complete = False
    st.session_state.last_result = None

if not st.session_state.messages:
    st.session_state.messages.append({"role": "assistant", "content": INTAKE_GREETING})

# ── Chat history ──────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Session summary panel ──────────────────────────────────────────────────────
if st.session_state.run_complete and st.session_state.last_result:
    result = st.session_state.last_result
    summary = result.get("session_summary")
    if summary:
        with st.expander("📋 Session Summary (JSON)", expanded=False):
            st.json(summary)

# ── Input ─────────────────────────────────────────────────────────────────────
if not st.session_state.run_complete:
    if user_input := st.chat_input("Share what's on your mind..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Processing..."):
                from src.graph import therapy_graph

                initial_state = TherapyState(
                    user_id=st.session_state.user_id,
                    session_id=st.session_state.session_id,
                    presenting_concern="",
                    messages=st.session_state.messages,
                    raw_emotion_input="",
                    emotion_scores=None,
                    dominant_emotion="",
                    risk_flag=False,
                    cbt_technique="",
                    cbt_response="",
                    techniques_used=[],
                    crisis_response="",
                    session_summary=None,
                    route="",
                )

                result = therapy_graph.invoke(initial_state)
                st.session_state.last_result = result
                st.session_state.run_complete = True

            if result.get("risk_flag"):
                response_text = result.get("crisis_response", "")
                st.error(response_text)
            else:
                response_text = result.get("cbt_response", "")
                emotion = result.get("dominant_emotion", "neutral")

                emotion_emoji = {
                    "sadness": "💙", "anger": "🔴", "fear": "💛",
                    "joy": "💚", "disgust": "🟤", "surprise": "🟡", "neutral": "⚪",
                }.get(emotion, "⚪")

                st.markdown(f"**Detected emotion:** {emotion_emoji} `{emotion}`")
                st.markdown(response_text)

            st.session_state.messages.append({"role": "assistant", "content": response_text})

        st.rerun()
else:
    st.info("Session complete. Refresh the page to start a new session.")

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🚨 Crisis Resources")
    st.markdown("""
- **988** — Suicide & Crisis Lifeline
- Text **HOME** to **741741**
- **911** — Emergency services
    """)
    st.divider()
    if st.button("🔄 New Session"):
        for key in ["session_id", "user_id", "messages", "run_complete", "last_result"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()
    st.divider()
    st.caption(f"Session ID: `{st.session_state.session_id}`")
