"""
LangGraph StateGraph definition for the therapy agent.
Wires intake → emotion_classifier → (cbt_response | crisis) → summarizer.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.nodes.cbt_response import cbt_response_node
from src.nodes.crisis import crisis_node
from src.nodes.emotion_classifier import emotion_classifier_node
from src.nodes.intake import intake_node
from src.nodes.summarizer import summarizer_node
from src.state import TherapyState


def route_after_classification(state: TherapyState) -> str:
    """Conditional edge: route to crisis or cbt based on risk flag."""
    return "crisis" if state.get("risk_flag", False) else "cbt_response"


def route_after_crisis(state: TherapyState) -> str:
    """Crisis always terminates — no summary generated."""
    return END


def build_graph() -> StateGraph:
    graph = StateGraph(TherapyState)

    # Add nodes
    graph.add_node("intake", intake_node)
    graph.add_node("emotion_classifier", emotion_classifier_node)
    graph.add_node("cbt_response", cbt_response_node)
    graph.add_node("crisis", crisis_node)
    graph.add_node("session_summary", summarizer_node)

    # Add edges
    graph.add_edge(START, "intake")
    graph.add_edge("intake", "emotion_classifier")
    graph.add_conditional_edges(
        "emotion_classifier",
        route_after_classification,
        {"crisis": "crisis", "cbt_response": "cbt_response"},
    )
    graph.add_conditional_edges(
        "crisis",
        route_after_crisis,
        {END: END},
    )
    graph.add_edge("cbt_response", "session_summary")
    graph.add_edge("session_summary", END)

    return graph.compile()


# Singleton — import this in app.py
therapy_graph = build_graph()
