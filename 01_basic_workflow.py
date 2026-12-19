# Flow: START -> prompt_llm -> END (stateless chat loop; each turn starts fresh with no memory).

from langgraph.graph import START, END, StateGraph, MessagesState
from config import get_llm

# Initialize shared Groq LLM
llm = get_llm()


# Single node: invoke LLM with current messages and append the reply
def prompt_llm(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# Build and compile the minimal graph (MessagesState appends via add_messages)
graph_builder = StateGraph(MessagesState)
graph_builder.add_node("prompt_llm", prompt_llm)
graph_builder.add_edge(START, "prompt_llm")
graph_builder.add_edge("prompt_llm", END)
graph = graph_builder.compile()

# CLI loop: invoke graph independently on every message
while True:
    user_message = input("Enter message: ")
    if user_message.strip().lower() in ("exit", "quit"):
        break

    result = graph.invoke({"messages": [{"role": "user", "content": user_message}]})
    print(result["messages"][-1].content)
