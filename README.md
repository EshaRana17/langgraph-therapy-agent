# 🌿 LangGraph Therapy Agent

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2-green)
![HuggingFace](https://img.shields.io/badge/Emotion%20Model-HuggingFace-yellow?logo=huggingface)
![Groq](https://img.shields.io/badge/LLM-Groq%20Llama3-purple)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A **stateful multi-node conversation agent** built with [LangGraph](https://github.com/langchain-ai/langgraph) that simulates a structured therapeutic intake workflow using cognitive-behavioral therapy (CBT) principles. The agent dynamically routes conversations based on emotion classification and crisis risk assessment.

---

## 🏗️ Agent Architecture

```
[START] → [intake_node] → [emotion_classifier_node]
                                ↓              ↓
                    [cbt_response_node]    [crisis_node ⚠️]
                                ↓
                    [session_summary_node] → [END]
```

### Node Breakdown

| Node | LLM | Description |
|---|---|---|
| **intake** | No | Collects presenting concern, initializes session state |
| **emotion_classifier** | No (HuggingFace local) | Classifies emotion using `distilRoBERTa`; sets `risk_flag` |
| **cbt_response** | Yes (Groq Llama3) | Maps emotion → CBT technique → personalized response |
| **crisis** | **No — hardcoded** | Static safe response with 988/Crisis Text Line — LLM never invoked |
| **session_summary** | Yes (Groq Llama3) | Structured JSON: emotion, techniques, risk flag, follow-up |

### Why This Matters for Clinical AI

The **crisis node design** is the key safety pattern: crisis responses are hardcoded rather than LLM-generated, eliminating any risk of hallucinated or inappropriate responses in the highest-stakes scenario. This mirrors best practices from clinical chatbot safety literature.

---

## 🔄 State Schema

```python
TherapyState = TypedDict({
    "user_id": str,
    "session_id": str,
    "presenting_concern": str,
    "messages": List[Dict[str, str]],
    "emotion_scores": EmotionScores,     # per-emotion probabilities
    "dominant_emotion": str,             # highest-scoring emotion label
    "risk_flag": bool,                   # triggers crisis routing
    "cbt_technique": str,                # selected intervention
    "cbt_response": str,                 # LLM-generated response
    "techniques_used": List[str],
    "crisis_response": str,
    "session_summary": SessionSummary,   # structured JSON summary
})
```

---

## 🧠 CBT Technique Mapping

| Dominant Emotion | CBT Technique | Rationale |
|---|---|---|
| Sadness | Behavioral Activation | Breaks depression–withdrawal cycle |
| Anger | Cognitive Restructuring | Challenges distorted interpretations |
| Fear | 5-4-3-2-1 Grounding | Returns attention to present moment |
| Disgust | Values Clarification | Reconnects with intrinsic motivation |
| Surprise | Psychoeducation | Normalizes intense reactions |
| Joy | Savoring & Gratitude | Strengthens positive emotional states |
| Neutral | Mindfulness Body Scan | Builds emotional awareness |

---

## 📁 Project Structure

```
langgraph-therapy-agent/
├── src/
│   ├── state.py                    # TherapyState TypedDict
│   ├── graph.py                    # LangGraph StateGraph wiring
│   ├── nodes/
│   │   ├── intake.py
│   │   ├── emotion_classifier.py   # HuggingFace distilRoBERTa
│   │   ├── cbt_response.py         # technique map + Groq LLM
│   │   ├── crisis.py               # hardcoded only
│   │   └── summarizer.py           # JSON session summary
│   └── app.py                      # Streamlit UI
├── diagrams/
│   └── agent_graph.md              # Mermaid architecture diagram
├── examples/
│   └── sample_session.json         # example full run output
├── .env.example
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/EshaRana17/langgraph-therapy-agent.git
cd langgraph-therapy-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # add your GROQ_API_KEY
streamlit run src/app.py
```

**Note:** The emotion classifier (`j-hartmann/emotion-english-distilroberta-base`) downloads ~250MB from HuggingFace on first run. Subsequent runs use the cached model.

---

## 🔬 Research Context

This project demonstrates **stateful agentic AI** for mental health applications — a rapidly growing area of clinical AI research. Key design decisions reflect recent findings:

- **Conditional routing based on risk flags** mirrors clinical triage logic (Woebot, Wysa safety architectures)
- **Emotion-to-technique mapping** is grounded in evidence-based CBT adaptation guidelines (Beck, 2020)
- **LLM bypass for crisis responses** is consistent with safety recommendations in *Ethical Design of AI Chatbots for Mental Health* (Torous et al., 2021, JMIR Mental Health)

---

## ⚠️ Disclaimer

This tool is for research and educational purposes only. It is not a substitute for professional mental health care.

**Crisis resources:**
- **988** — Suicide & Crisis Lifeline (call or text)
- Text **HOME** to **741741** — Crisis Text Line
- **911** — Emergency services
