# Flow: Define stub graph matching 06_human_in_the_loop.py -> compile -> export Mermaid diagram to graph.png.

from pathlib import Path
from typing import Annotated, TypedDict
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages


# Minimal state schema matching the HITL workflow
class State(TypedDict):
    messages: Annotated[list, add_messages]
    message_intent: str | None
    next_node: str | None


# Placeholder node so the graph topology can be compiled without API keys
def noop(state: State):
    return {}


# Assemble nodes and edges matching 06_human_in_the_loop.py
graph_builder = StateGraph(State)
graph_builder.add_node("classifier", noop)
graph_builder.add_node("chat_agent", noop)
graph_builder.add_node("rag_agent", noop)
graph_builder.add_node("accept_coding", noop)
graph_builder.add_node("coding_agent", noop)

graph_builder.add_edge(START, "classifier")
graph_builder.add_conditional_edges(
    "classifier",
    lambda state: state["message_intent"],
    {
        "chat": "chat_agent",
        "knowledge": "rag_agent",
        "code": "accept_coding",
    },
)
graph_builder.add_conditional_edges(
    "accept_coding",
    lambda state: END if state.get("next_node") == "denied" else "coding_agent",
    {
        END: END,
        "coding_agent": "coding_agent",
    },
)
graph_builder.add_edge("chat_agent", END)
graph_builder.add_edge("rag_agent", END)
graph_builder.add_edge("coding_agent", END)

# Compile and render PNG (falls back to printing raw Mermaid syntax if offline)
graph = graph_builder.compile()
output_path = Path(__file__).resolve().parent / "graph.png"

try:
    graph.get_graph().draw_mermaid_png(output_file_path=str(output_path))
    print(f"Saved graph image to {output_path}")
except Exception as e:
    print(f"Could not render PNG ({e}). Mermaid definition:")
    print(graph.get_graph().draw_mermaid())
