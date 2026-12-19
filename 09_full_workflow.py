# Flow: START -> classifier -> chat_agent / rag_agent / (prepare_coding_request -> accept_coding <-> revise -> coding_agent) -> END.

import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Annotated, Literal, TypedDict
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt
from config import WORKSPACE_DIR, get_llm, get_embeddings, load_knowledge

# Initialize shared Groq LLM and local vector store
llm = get_llm()
vector_store = InMemoryVectorStore(get_embeddings())
vector_store.add_documents([Document(page_content=text) for text in load_knowledge()])


# Pydantic schema enforcing one of three allowed intents
class IntentClassifier(BaseModel):
    message_intent: Literal["chat", "knowledge", "code"] = Field(
        ...,
        description="Classify whether the user wants to just chat, ask for knowledge, or change code in the project.",
    )


# Custom state carrying message history, intent, and dynamic routing target
class State(TypedDict):
    messages: Annotated[list, add_messages]
    message_intent: str | None
    next_node: str | None


# Classifier node: route message to chat, knowledge, or code
def classify_intent(state: State):
    structured_llm = llm.with_structured_output(IntentClassifier)
    result = structured_llm.invoke([
        {"role": "system", "content": "Classify whether the user wants to chat, retrieve knowledge, or change code."},
        {"role": "user", "content": state["messages"][-1].content},
    ])
    return {"message_intent": result.message_intent}


# Chat branch node
def prompt_llm_chat(state: State):
    messages = [SystemMessage(content="You are a talkative chatbot for fun. Be nice.")] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [{"role": "assistant", "content": response.content}]}


# RAG branch node: retrieve top-3 context chunks and answer strictly from them
def prompt_llm_rag(state: State):
    query = state["messages"][-1].content
    docs = vector_store.similarity_search(query, k=3)
    context = "\n".join(f"- {doc.page_content}" for doc in docs)

    system_prompt = (
        "You are a RAG agent. Answer the user using only the context below. "
        "If the answer is not in it, say you don't know.\n\n"
        f"Context:\n{context}"
    )
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [{"role": "assistant", "content": response.content}]}


# Prompt-rewriting node: inject conversation history into a standalone Claude Code instruction
def prepare_coding_request(state: State):
    system_prompt = (
        "Rewrite the latest user coding request into a clear instruction for Claude Code. "
        "Use the conversation history as context. Only output the instruction, no explanation."
    )
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [{"role": "assistant", "content": response.content}]}


# Human-in-the-loop gate: approve -> coding_agent, deny -> END, revision -> rewrite again
def accept_coding(state: State):
    draft_prompt = state["messages"][-1].content
    decision = interrupt(
        f"About to run Claude Code with request:\n{draft_prompt}\nApprove (yes/no) or type a revised request:"
    )
    raw = str(decision).strip()
    lower = raw.lower()

    if lower in ("y", "yes", "approve", "ok", "okay"):
        return {"next_node": "coding_agent"}
    if lower in ("n", "no", "deny", "cancel"):
        return {
            "messages": [{"role": "assistant", "content": "Coding request was denied by the user."}],
            "next_node": "denied",
        }
    return {
        "messages": [{"role": "user", "content": raw}],
        "next_node": "prepare_coding_request",
    }


# Coding branch node: execute the finalized instruction via Claude Code CLI in workspace/
def prompt_llm_code(state: State):
    coding_prompt = state["messages"][-1].content
    claude_bin = shutil.which("claude")
    if not claude_bin:
        return {"messages": [{"role": "assistant", "content": "Claude Code CLI not found in PATH."}]}

    result = subprocess.run(
        [claude_bin, "-p", coding_prompt, "--permission-mode", "acceptEdits"],
        cwd=str(WORKSPACE_DIR),
        capture_output=True,
        text=True,
    )
    output = result.stdout.strip() or result.stderr.strip() or "Done."
    return {"messages": [{"role": "assistant", "content": output}]}


# Register all workflow nodes
graph_builder = StateGraph(State)
graph_builder.add_node("classifier", classify_intent)
graph_builder.add_node("chat_agent", prompt_llm_chat)
graph_builder.add_node("rag_agent", prompt_llm_rag)
graph_builder.add_node("prepare_coding_request", prepare_coding_request)
graph_builder.add_node("accept_coding", accept_coding)
graph_builder.add_node("coding_agent", prompt_llm_code)

# Wire routing, preparation -> approval gate, and revision loop back to prepare_coding_request
graph_builder.add_edge(START, "classifier")
graph_builder.add_conditional_edges(
    "classifier",
    lambda state: state["message_intent"],
    {
        "chat": "chat_agent",
        "knowledge": "rag_agent",
        "code": "prepare_coding_request",
    },
)
graph_builder.add_edge("prepare_coding_request", "accept_coding")
graph_builder.add_conditional_edges(
    "accept_coding",
    lambda state: END if state.get("next_node") == "denied" else state["next_node"],
    {
        END: END,
        "coding_agent": "coding_agent",
        "prepare_coding_request": "prepare_coding_request",
    },
)
graph_builder.add_edge("chat_agent", END)
graph_builder.add_edge("rag_agent", END)
graph_builder.add_edge("coding_agent", END)

# Compile graph with checkpointer (required for interrupt/resume)
checkpointer = InMemorySaver()
graph = graph_builder.compile(checkpointer=checkpointer)

# Best-effort diagram export to graph.png
output_path = Path(__file__).resolve().parent / "graph.png"
try:
    graph.get_graph().draw_mermaid_png(output_file_path=str(output_path))
except Exception:
    pass

# CLI loop: keep handling interrupts until approved or denied
config = {"configurable": {"thread_id": str(uuid.uuid4())}}

while True:
    user_message = input("Enter message: ")
    if user_message.strip().lower() in ("exit", "quit"):
        break

    result = graph.invoke(
        {"messages": [{"role": "user", "content": user_message}]},
        config=config,
    )
    while "__interrupt__" in result:
        prompt = result["__interrupt__"][0].value
        decision = input(f"{prompt}\n> ")
        result = graph.invoke(Command(resume=decision), config=config)

    print(result["messages"][-1].content)
