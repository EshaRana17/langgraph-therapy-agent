# LangGraph Therapy Agent — Architecture Diagram

```mermaid
graph TD
    START([START]) --> intake[Intake Node\nCollect presenting concern\nInitialize session state]
    intake --> emotion[Emotion Classifier Node\nHuggingFace distilRoBERTa\nDetect: joy/sadness/anger/fear/disgust/surprise/neutral]
    
    emotion -->|risk_flag = True\ncrisis keywords detected| crisis[Crisis Node\nHARDCODED response only\nNO LLM invoked\n988 + Crisis Text Line]
    emotion -->|risk_flag = False| cbt[CBT Response Node\nSelect technique by emotion\nGroq LLaMA3 generates response]
    
    crisis --> END_CRISIS([END])
    cbt --> summary[Session Summary Node\nGroq generates JSON summary\ndominant_emotion, techniques_used,\nrisk_flag, suggested_followup]
    summary --> END_NORMAL([END])

    style crisis fill:#ff4444,color:#fff
    style END_CRISIS fill:#ff4444,color:#fff
    style emotion fill:#4488ff,color:#fff
    style cbt fill:#44aa44,color:#fff
    style summary fill:#aa44aa,color:#fff
```

## Node Descriptions

| Node | LLM Used | Purpose |
|---|---|---|
| `intake` | No | Collect and structure the presenting concern |
| `emotion_classifier` | No (HuggingFace local) | Classify emotion, set risk_flag |
| `cbt_response` | Yes (Groq Llama3) | Select CBT technique, generate therapeutic response |
| `crisis` | **No — hardcoded** | Safe, static crisis response with crisis line info |
| `session_summary` | Yes (Groq Llama3) | Generate structured JSON session summary |

## State Schema

```python
TherapyState = TypedDict({
    "user_id": str,
    "session_id": str,
    "presenting_concern": str,
    "messages": List[Dict],
    "emotion_scores": EmotionScores,  # per-emotion probabilities
    "dominant_emotion": str,
    "risk_flag": bool,
    "cbt_technique": str,
    "cbt_response": str,
    "techniques_used": List[str],
    "crisis_response": str,
    "session_summary": SessionSummary,
    "route": str,
})
```
