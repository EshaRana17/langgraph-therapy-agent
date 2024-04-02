"""
Emotion classifier node: uses HuggingFace distilRoBERTa to classify emotion
from the user's presenting concern. Routes to crisis if high-risk pattern detected.
"""

from __future__ import annotations

from typing import Dict

from src.state import EmotionScores, TherapyState

CRISIS_KEYWORDS = {
    "suicide", "suicidal", "kill myself", "end my life", "want to die",
    "self-harm", "self harm", "hurt myself", "better off dead",
    "no reason to live", "overdose",
}

# Lazy-loaded to avoid slow imports at module level
_classifier = None


def _get_classifier():
    global _classifier
    if _classifier is None:
        from transformers import pipeline
        _classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,
            device=-1,  # CPU
        )
    return _classifier


def _has_crisis_keyword(text: str) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in CRISIS_KEYWORDS)


def classify_emotion(text: str) -> EmotionScores:
    clf = _get_classifier()
    results = clf(text[:512])[0]  # model max 512 tokens
    scores = {item["label"].lower(): round(item["score"], 4) for item in results}
    # Normalize to expected keys
    return EmotionScores(
        joy=scores.get("joy", 0.0),
        sadness=scores.get("sadness", 0.0),
        anger=scores.get("anger", 0.0),
        fear=scores.get("fear", 0.0),
        disgust=scores.get("disgust", 0.0),
        surprise=scores.get("surprise", 0.0),
        neutral=scores.get("neutral", 0.0),
    )


def emotion_classifier_node(state: TherapyState) -> Dict:
    text = state.get("presenting_concern", "")

    crisis_flag = _has_crisis_keyword(text)

    try:
        scores = classify_emotion(text)
        dominant = max(scores, key=lambda k: scores[k])
        sadness_score = scores.get("sadness", 0.0)
    except Exception:
        # Fallback if model unavailable
        scores = EmotionScores(
            joy=0.0, sadness=0.5, anger=0.0, fear=0.0,
            disgust=0.0, surprise=0.0, neutral=0.5
        )
        dominant = "neutral"
        sadness_score = 0.5

    # Route to crisis if keyword match or very high sadness + risk language
    is_crisis = crisis_flag or (sadness_score > 0.8 and crisis_flag)
    route = "crisis" if is_crisis else "cbt"

    return {
        "raw_emotion_input": text,
        "emotion_scores": scores,
        "dominant_emotion": dominant,
        "risk_flag": is_crisis,
        "route": route,
    }
