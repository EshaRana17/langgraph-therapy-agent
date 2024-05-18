"""
Session summary node: generates a structured JSON summary of the session.
"""

from __future__ import annotations

import json
import os
from typing import Dict

from src.state import SessionSummary, TherapyState

SUMMARY_PROMPT = """Based on this therapy session, generate a structured JSON summary.

Session data:
- Presenting concern: {concern}
- Dominant emotion detected: {emotion}
- CBT techniques used: {techniques}
- Risk flag triggered: {risk_flag}
- Number of user messages: {msg_count}

Return ONLY valid JSON matching this exact structure:
{{
  "dominant_emotion": "<string>",
  "techniques_used": ["<technique1>", ...],
  "risk_flag": <true|false>,
  "session_length": <integer: number of messages>,
  "suggested_followup": "<1 sentence: what the user should do next>"
}}"""


def summarizer_node(state: TherapyState) -> Dict:
    concern = state.get("presenting_concern", "")
    emotion = state.get("dominant_emotion", "neutral")
    techniques = state.get("techniques_used", [])
    risk_flag = state.get("risk_flag", False)
    messages = state.get("messages", [])

    default_summary = SessionSummary(
        dominant_emotion=emotion,
        techniques_used=techniques,
        risk_flag=risk_flag,
        session_length=len(messages),
        suggested_followup="Practice the suggested exercises daily and consider speaking with a licensed therapist.",
    )

    try:
        from langchain_groq import ChatGroq
        llm = ChatGroq(
            model="llama3-8b-8192",
            temperature=0.1,
            max_tokens=300,
            api_key=os.getenv("GROQ_API_KEY"),
        )
        prompt = SUMMARY_PROMPT.format(
            concern=concern[:300],
            emotion=emotion,
            techniques=", ".join(techniques) if techniques else "none",
            risk_flag=str(risk_flag).lower(),
            msg_count=len(messages),
        )
        response = llm.invoke(prompt)
        raw = response.content if hasattr(response, "content") else str(response)

        # Extract JSON block if wrapped in markdown
        if "```" in raw:
            raw = raw.split("```")[1].strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()

        parsed = json.loads(raw)
        summary = SessionSummary(
            dominant_emotion=parsed.get("dominant_emotion", emotion),
            techniques_used=parsed.get("techniques_used", techniques),
            risk_flag=parsed.get("risk_flag", risk_flag),
            session_length=parsed.get("session_length", len(messages)),
            suggested_followup=parsed.get("suggested_followup", default_summary["suggested_followup"]),
        )
    except Exception:
        summary = default_summary

    return {"session_summary": summary, "route": "end"}
