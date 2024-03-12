"""
Shared conversation state for the LangGraph therapy agent.
All nodes read from and write to this TypedDict.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class EmotionScores(TypedDict):
    joy: float
    sadness: float
    anger: float
    fear: float
    disgust: float
    surprise: float
    neutral: float


class SessionSummary(TypedDict):
    dominant_emotion: str
    techniques_used: List[str]
    risk_flag: bool
    session_length: int
    suggested_followup: str


class TherapyState(TypedDict):
    # Populated by intake_node
    user_id: str
    session_id: str
    presenting_concern: str
    messages: List[Dict[str, str]]

    # Populated by emotion_classifier_node
    raw_emotion_input: str
    emotion_scores: Optional[EmotionScores]
    dominant_emotion: str
    risk_flag: bool

    # Populated by cbt_response_node
    cbt_technique: str
    cbt_response: str
    techniques_used: List[str]

    # Populated by crisis_node
    crisis_response: str

    # Populated by session_summary_node
    session_summary: Optional[SessionSummary]

    # Internal routing
    route: str
