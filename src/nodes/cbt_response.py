"""
CBT response node: selects a CBT technique based on the dominant emotion
and generates a personalized therapeutic response using the LLM.
"""

from __future__ import annotations

import os
from typing import Dict

from src.state import TherapyState

TECHNIQUE_MAP = {
    "sadness": {
        "technique": "Behavioral Activation",
        "description": "Schedule small, meaningful activities to counteract withdrawal and low mood.",
        "exercises": [
            "1. Activity monitoring: track what you do and rate your mood (0-10) after each activity.",
            "2. Schedule one pleasurable activity today, no matter how small (5-min walk, calling a friend).",
            "3. Notice the connection between action and mood — movement creates momentum.",
        ],
    },
    "anger": {
        "technique": "Cognitive Restructuring",
        "description": "Examine the thoughts driving anger and test their accuracy.",
        "exercises": [
            "1. Pause and name the thought: 'I'm telling myself that...'",
            "2. Check the evidence: Is this thought a fact or an interpretation?",
            "3. Generate an alternative perspective that is more balanced.",
        ],
    },
    "fear": {
        "technique": "Grounding (5-4-3-2-1)",
        "description": "Return attention to the present moment when anxiety is overwhelming.",
        "exercises": [
            "1. Name 5 things you can SEE right now.",
            "2. Touch 4 surfaces and notice the textures.",
            "3. Listen for 3 distinct sounds.",
            "4. Identify 2 things you can smell.",
            "5. Notice 1 taste in your mouth.",
        ],
    },
    "disgust": {
        "technique": "Values Clarification",
        "description": "Reconnect with what matters most to move past aversion.",
        "exercises": [
            "1. List 3 things you genuinely value (not obligations).",
            "2. Ask: Is my reaction aligned with my values, or driven by avoidance?",
            "3. Take one small action today that reflects a value you listed.",
        ],
    },
    "surprise": {
        "technique": "Psychoeducation + Normalization",
        "description": "Understand your reaction and normalize the experience.",
        "exercises": [
            "1. Write about what surprised you and why it felt significant.",
            "2. Ask: 'Is my reaction proportionate to the event?'",
            "3. Remind yourself: strong reactions to unexpected events are normal.",
        ],
    },
    "neutral": {
        "technique": "Mindfulness Body Scan",
        "description": "Cultivate present-moment awareness and emotional contact.",
        "exercises": [
            "1. Sit comfortably and close your eyes.",
            "2. Slowly scan from head to toe, noticing sensations without judgment.",
            "3. When your mind wanders, gently return to the body scan.",
        ],
    },
    "joy": {
        "technique": "Savoring and Gratitude",
        "description": "Strengthen positive emotional states through intentional attention.",
        "exercises": [
            "1. Pause and fully notice what you appreciate about this moment.",
            "2. Write down 3 specific things you are grateful for today.",
            "3. Share your positive experience with someone you trust.",
        ],
    },
}

CBT_PROMPT = """You are a warm, empathetic cognitive-behavioral therapist assistant.
The user has shared a presenting concern. Based on the emotion analysis,
the appropriate CBT technique is: {technique} ({technique_description}).

The user's concern: "{concern}"

Please respond with:
1. A brief empathetic validation (2-3 sentences acknowledging their experience without judgment)
2. A clear explanation of why {technique} may be helpful for what they described
3. An introduction to the exercises below

Keep your tone warm, non-clinical, and encouraging. Do not diagnose.
After your response, the exercises will be displayed automatically."""


def cbt_response_node(state: TherapyState) -> Dict:
    dominant = state.get("dominant_emotion", "neutral")
    concern = state.get("presenting_concern", "")
    techniques_used = state.get("techniques_used", [])

    technique_info = TECHNIQUE_MAP.get(dominant, TECHNIQUE_MAP["neutral"])
    technique_name = technique_info["technique"]

    try:
        from langchain_groq import ChatGroq
        llm = ChatGroq(
            model="llama3-8b-8192",
            temperature=0.4,
            max_tokens=512,
            api_key=os.getenv("GROQ_API_KEY"),
        )
        prompt = CBT_PROMPT.format(
            technique=technique_name,
            technique_description=technique_info["description"],
            concern=concern[:400],
        )
        response = llm.invoke(prompt)
        llm_text = response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        llm_text = (
            f"I hear that you're going through a difficult time. "
            f"Based on what you've shared, I'd like to introduce you to {technique_name}, "
            f"which may help with what you're experiencing."
        )

    exercise_text = "\n".join(technique_info["exercises"])
    full_response = f"{llm_text}\n\n**{technique_name} — Exercises:**\n{exercise_text}"

    updated_techniques = techniques_used + [technique_name]

    return {
        "cbt_technique": technique_name,
        "cbt_response": full_response,
        "techniques_used": updated_techniques,
        "route": "summarize",
    }
