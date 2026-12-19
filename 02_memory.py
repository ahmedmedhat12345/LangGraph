# Flow: START -> prompt_llm -> END (same graph as 01, plus InMemorySaver checkpointer keyed by thread_id).

import uuid
from langgraph.graph import START, END, StateGraph, MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from config import get_llm

# Initialize shared Groq LLM
llm = get_llm()


# Single node: invoke LLM using accumulated thread messages
def prompt_llm(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# Build the graph structure
graph_builder = StateGraph(MessagesState)
graph_builder.add_node("prompt_llm", prompt_llm)
graph_builder.add_edge(START, "prompt_llm")
graph_builder.add_edge("prompt_llm", END)

# Attach in-memory checkpointer (swap for SqliteSaver/PostgresSaver in production)
checkpointer = InMemorySaver()
graph = graph_builder.compile(checkpointer=checkpointer)

# Fixed thread_id persists conversation state across loop iterations
config = {"configurable": {"thread_id": str(uuid.uuid4())}}

# CLI loop: pass config on every invoke to preserve memory
while True:
    user_message = input("Enter message: ")
    if user_message.strip().lower() in ("exit", "quit"):
        break

    result = graph.invoke(
        {"messages": [{"role": "user", "content": user_message}]},
        config=config,
    )
    print(result["messages"][-1].content)
