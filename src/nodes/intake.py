"""
Intake node: greets the user and collects the presenting concern.
Stores structured intake data in state.
"""

from __future__ import annotations

import uuid
from typing import Dict

from src.state import TherapyState

INTAKE_GREETING = """Hello, and welcome. I'm here to listen and support you today.

Before we begin, I want to be clear: I'm an AI assistant — not a therapist.
I can offer information, evidence-based coping strategies, and a space to reflect,
but I cannot replace professional mental health care.

**If you are in immediate danger, please call 988 (US) or text HOME to 741741.**

To get started: could you share, in your own words, what's been on your mind
or what brought you here today?"""


def intake_node(state: TherapyState) -> Dict:
    """Collect the presenting concern from the conversation so far."""
    messages = state.get("messages", [])

    user_messages = [m["content"] for m in messages if m.get("role") == "user"]

    if not user_messages:
        presenting_concern = "Not yet provided"
    else:
        presenting_concern = user_messages[-1]

    return {
        "user_id": state.get("user_id", str(uuid.uuid4())[:8]),
        "session_id": state.get("session_id", str(uuid.uuid4())[:8]),
        "presenting_concern": presenting_concern,
        "techniques_used": [],
        "risk_flag": False,
        "route": "classify",
    }
