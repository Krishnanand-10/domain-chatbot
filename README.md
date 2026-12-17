# Domain Chatbot — University Help-Desk Assistant

**Case Study 2:** A local conversational assistant with multi-turn memory, a defined persona, and safety guardrails, built using a small open-source LLM to evaluate how system prompts and fine-tuning change model behaviour.

## Objective & Scenario

- **Objective:** Build a conversational assistant with memory, a defined persona, and safety rules using a small open-source instruct LLM, and test how system prompts and fine-tuning alter its behaviour.
- **Scenario:** A university help-desk bot that answers student questions about **admissions, fee deadlines, timetables, labs, and events** in a polite and consistent tone.

## Models & Tools

- **Local LLM Serving:** Instruct LLM (e.g., `llama3.2:3b`, `qwen3:8b`, Phi-3 mini, or Gemma) served locally with [Ollama](https://ollama.com/) or [llama.cpp](https://github.com/ggerganov/llama.cpp)
- **Conversation Memory:** Sliding-window multi-turn message history with optional SQLite persistence (`ConversationMemory`)
- **Knowledge Retrieval & Guardrails:** Structured university FAQ knowledge base (`KnowledgeBase`) and input/output safety checks (`SafetyGuardrails`)
- **Fine-Tuning (Optional):** LoRA / QLoRA fine-tuning with Hugging Face PEFT (`scripts/finetune_lora.py`)
- **Web UI:** Gradio (`app.py`)

## Repository Structure

```text
domain-chatbot/
├── .env.example                    # Template for local environment variables
├── .gitignore                      # Excludes venv, .env, model weights, caches, and logs
├── CONTRIBUTING.md                 # Collaborator setup, workflow, and testing checklist
├── README.md                       # Project overview, quickstart, and OpenSpec workflow
├── pyproject.toml                  # Package metadata, dependencies, and pytest config
├── requirements.txt                # Core and dev Python dependencies
├── app.py                          # Gradio web UI entrypoint (create_app)
├── data/
│   ├── university_faq.json         # Structured university FAQ entries across 5 categories
│   └── finetune_dataset.jsonl      # Instruction-tuning dataset for optional LoRA fine-tuning
├── docs/
│   └── ARCHITECTURE.md             # System architecture, request pipeline, and methodology
├── openspec/
│   ├── config.yaml                 # OpenSpec project configuration
│   ├── specs/                      # Canonical specifications
│   └── changes/                    # Active and archived OpenSpec change proposals
├── scripts/
│   ├── evaluate.py                 # Baseline vs. constrained prompt evaluation harness
│   └── finetune_lora.py            # Optional LoRA/QLoRA fine-tuning script
├── src/
│   └── domain_chatbot/
│       ├── __init__.py
│       ├── config.py               # Environment-backed Settings dataclass
│       ├── knowledge_base.py       # FAQ loader, keyword search, and context formatter
│       ├── memory.py               # Multi-turn ConversationMemory (in-memory / SQLite)
│       ├── guardrails.py           # Input/output SafetyGuardrails
│       ├── prompts.py              # Baseline and constrained system prompt builders
│       ├── llm_client.py           # OllamaClient wrapper for local inference
│       └── chat_service.py         # UniversityChatService orchestrating the pipeline
└── tests/
    ├── __init__.py
    ├── test_config_kb.py           # Settings & KnowledgeBase tests
    ├── test_memory_guardrails.py   # ConversationMemory & SafetyGuardrails tests
    ├── test_prompts_chat.py        # Prompts & UniversityChatService tests
    └── test_eval_ui.py             # Evaluation, fine-tuning dry-run, and Gradio UI tests
```

## Getting Started (For Collaborators)

### 1. Clone and Configure Environment

```bash
git clone https://github.com/Krishnanand-10/domain-chatbot.git
cd domain-chatbot
cp .env.example .env
```

> [!IMPORTANT]
> `.env` is gitignored so local ports, model names, and tokens stay private. Always check `.env.example` after pulling to see if new variables were added.

### 2. Set Up Python Environment

Using **`uv`** (recommended):

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Or using standard **`venv` + `pip`**:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For optional LoRA/QLoRA fine-tuning dependencies (`peft`, `transformers`, `datasets`, `bitsandbytes`, `accelerate`, `trl`):

```bash
pip install -e ".[finetune]"
```

### 3. Pull and Serve a Local Model

```bash
ollama pull llama3.2:3b
ollama serve
```

You can also use another locally available Ollama model (e.g., `qwen3:8b`) by setting `MODEL_NAME` in `.env`.

If using `llama.cpp` or Hugging Face PEFT instead of Ollama, place downloaded `.gguf` weights in `models/` or LoRA adapters in `lora_adapters/` (both are gitignored).

### 4. Run the Web App

```bash
python app.py
```

Open the local Gradio URL printed in the terminal to chat with the assistant, switch between `constrained` and `baseline` prompt modes, and test multi-turn memory.

### 5. Run the Automated Test Suite

```bash
pytest -v
```

All unit and integration tests use mocked LLM clients so they run fast, offline, and deterministically.

### 6. Run Prompt Evaluation

Run a fast offline dry-run to verify the evaluation harness and metrics structure:

```bash
python scripts/evaluate.py --dry-run
```

Run a live evaluation comparing `baseline` vs. `constrained` system prompts against your local Ollama instance:

```bash
python scripts/evaluate.py --model llama3.2:3b
```

### 7. Optional LoRA Fine-Tuning

Validate the fine-tuning dataset without running GPU training:

```bash
python scripts/finetune_lora.py --dry-run
```

Run LoRA fine-tuning on `data/finetune_dataset.jsonl` (requires `.[finetune]` dependencies and a compatible GPU):

```bash
python scripts/finetune_lora.py
```

## OpenSpec Workflow

This repository uses **OpenSpec** under `openspec/` to specify requirements, design decisions, and task breakdowns before implementation:

- `openspec/config.yaml` — Project-level OpenSpec configuration.
- `openspec/specs/` — Canonical system specifications.
- `openspec/changes/` — Proposed and archived feature/change specs (such as `build-university-helpdesk-chatbot/`).

To validate specs and active changes:

```bash
openspec validate --strict --all
```

## What Is Gitignored (And How to Recreate It)

To keep the repository lightweight and secure, `.gitignore` excludes:

- **Secrets & Env:** `.env`, `.env.*` (use `.env.example` as your template), `.streamlit/secrets.toml`
- **Model Weights & Training Artifacts:** `*.gguf`, `*.bin`, `*.safetensors`, `*.pt`, `models/`, `checkpoints/`, `adapters/`, `lora_adapters/`, `hf_cache/`, `outputs/`
- **Runtime Caches & Logs:** `.venv/`, `__pycache__/`, `.gradio/`, `flagged/`, `logs/`, `*.db`, `*.sqlite3`

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full collaborator guide, branching workflow, and evaluation checklist.

## Evaluation Focus

- **System Prompting:** Compare baseline vs. constrained system prompts for tone, domain adherence, and safe refusals on out-of-scope queries.
- **Fine-Tuning (Optional):** Compare prompt-only behaviour against a LoRA/QLoRA fine-tuned adapter on university FAQ data.
