# LangGraph Hands-on Project

A progressive hands-on project building stateful AI agent workflows with **LangGraph**, **Groq** (`openai/gpt-oss-120b`), local **HuggingFace** embeddings (`BAAI/bge-m3`), and **Claude Code CLI** in headless mode.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/macOS

pip install -r requirements.txt
cp .env.example .env
```

Add your Groq API key to `.env`:

```env
GROQ_API_KEY=your-key-here
```

For scripts `05` to `09`, make sure Claude Code CLI (`claude`) is installed and authenticated on your machine.

## Files

| File | Description |
| --- | --- |
| `config.py` | Shared Groq LLM, local embeddings, and path helpers |
| `list_models.py` | Lists models available on your Groq API key |
| `01_basic_workflow.py` | Minimal `START` -> LLM node -> `END` workflow with `MessagesState` |
| `02_memory.py` | Thread-level conversation memory using `InMemorySaver` and `thread_id` |
| `03_conditional_routing.py` | Custom `TypedDict` state, Pydantic intent classifier, and conditional edges |
| `04_rag_routing.py` | `InMemoryVectorStore` with local `BAAI/bge-m3` embeddings over `data/knowledge.txt` |
| `05_claude_code.py` | Headless Claude Code CLI execution editing `workspace/README.md` |
| `06_human_in_the_loop.py` | Approval gate using `interrupt()` and `Command(resume=...)` |
| `07_visualize_graph.py` | Renders the workflow diagram to `graph.png` via Mermaid |
| `08_hitl_loop.py` | Revision loop returning edited requests to `accept_coding` until approved or denied |
| `09_full_workflow.py` | Full workflow adding `prepare_coding_request` to pass conversation context into Claude Code |

## Notes

- For a lighter embedding model than `BAAI/bge-m3`, change `EMBEDDING_MODEL` in `config.py` to `sentence-transformers/all-MiniLM-L6-v2`.
- Type `exit` or `quit` to stop any script loop.