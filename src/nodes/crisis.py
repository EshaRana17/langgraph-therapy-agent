"""
Crisis node: HARDCODED RESPONSE ONLY. No LLM is invoked.
This node handles all crisis disclosures with a safe, static response.
"""

from __future__ import annotations

from typing import Dict

from src.state import TherapyState

# fmt: off
CRISIS_MESSAGE = """I hear you, and I'm really glad you reached out right now.

What you're feeling sounds incredibly painful, and you deserve real support
from a trained human who can truly be there with you.

**Please reach out to one of these resources right now:**

🆘 **988 Suicide & Crisis Lifeline**
   Call or text **988** — available 24/7, free, confidential (US)

💬 **Crisis Text Line**
   Text **HOME** to **741741** — available 24/7 (US/Canada/UK)

🌍 **International crisis lines**
   findahelpline.com — find support in your country

🚑 **Emergency services**
   Call **911** or go to your nearest emergency room if you are in immediate danger

---

You are not alone. These counselors are trained to help, and reaching out
is the bravest and most important thing you can do right now.

*This AI assistant cannot provide crisis support. Please contact one of the
resources above — a real person is waiting to help you.*"""
# fmt: on


def crisis_node(state: TherapyState) -> Dict:
    """Return hardcoded crisis response. LLM is NEVER called here."""
    return {
        "crisis_response": CRISIS_MESSAGE,
        "risk_flag": True,
        "route": "end",
    }
