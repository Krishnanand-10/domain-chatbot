# Proposal

## Why

Students frequently ask repetitive, time-sensitive questions about university admissions, fee deadlines, academic timetables, laboratory schedules, and campus events. Meanwhile, Case Study 2 requires building a local-first conversational assistant powered by a small open-source instruct LLM (defaulting to `llama3.2:3b` via Ollama) that demonstrates how structured system prompting, multi-turn conversation memory, safety guardrails, and optional LoRA fine-tuning alter model behaviour compared to an unconstrained baseline.

Currently, the repository contains only initial documentation (`README.md`, `CONTRIBUTING.md`), `.env.example`, and `.gitignore`. Implementing the full modular application, curated university FAQ knowledge base, Gradio chat interface, evaluation harness, optional LoRA fine-tuning script, and automated test suite turns the repository into a complete, reproducible university help-desk assistant.

## What Changes

- Introduce environment-driven runtime configuration and a local Ollama LLM client with configurable model selection, decoding temperature, and graceful backend error handling.
- Add a curated university FAQ knowledge base covering five core campus domains (admissions, fee deadlines, timetables, labs, and events) with lightweight local retrieval for prompt grounding.
- Implement thread-safe multi-turn conversation memory with a configurable sliding window (`MAX_HISTORY_TURNS`), per-session isolation, and optional SQLite persistence.
- Define switchable `baseline` and `constrained` system prompt modes to establish the polite "UniDesk Assistant" help-desk persona and enable side-by-side prompt evaluation.
- Add deterministic pre- and post-generation safety and scope guardrails to resist prompt injection, block unsafe content, refuse academic dishonesty, and politely decline out-of-scope queries in character.
- Build a Gradio web UI (`app.py`) with multi-turn chat, prompt-mode toggling, conversation reset, and quick-start university sample queries.
- Provide an automated prompt evaluation harness (`scripts/evaluate.py`), an instruction-tuning JSONL dataset (`data/finetune_dataset.jsonl`), and an optional Hugging Face PEFT LoRA/QLoRA fine-tuning script (`scripts/finetune_lora.py`).
- Add a comprehensive offline `pytest` test suite (`tests/`) covering every core module and integration path.

## Capabilities

### New Capabilities
- `local-llm-configuration`: Environment-driven application settings and local Ollama LLM chat client with configurable defaults and graceful failure reporting.
- `university-faq-knowledge-base`: Structured university help-desk FAQ repository across admissions, fee deadlines, timetables, labs, and events with lightweight local search and context formatting.
- `conversation-memory`: Thread-safe multi-turn per-session message history management with configurable sliding-window retention and optional SQLite persistence.
- `persona-and-prompting`: Switchable `baseline` and `constrained` system prompt modes establishing the UniDesk university help-desk persona, KB grounding, and office-referral discipline.
- `safety-and-scope-guardrails`: Input/output guardrails detecting prompt injection, unsafe content, academic-cheating attempts, and out-of-scope queries with polite in-character refusals.
- `gradio-web-ui`: Interactive Gradio chat interface exposing multi-turn conversation, live prompt-mode switching, session reset, and sample campus questions.
- `evaluation-and-finetuning`: Reproducible evaluation harness comparing baseline vs constrained modes and optional PEFT LoRA/QLoRA fine-tuning pipeline over university FAQ instruction data.
- `automated-test-suite`: Offline automated test suite validating configuration, FAQ retrieval, memory retention, prompting, guardrails, chat orchestration, and evaluation logic.

### Modified Capabilities

## Impact

- **New Python package (`src/domain_chatbot/`):** `config.py`, `knowledge_base.py`, `prompts.py`, `memory.py`, `guardrails.py`, `llm_client.py`, `chat_service.py`.
- **Entry points & scripts:** `app.py` (Gradio UI), `scripts/evaluate.py` (evaluation harness), `scripts/finetune_lora.py` (optional LoRA fine-tuning).
- **Data artifacts:** `data/university_faq.json` (FAQ knowledge base), `data/finetune_dataset.jsonl` (chat-format LoRA training dataset).
- **Tests & packaging:** `tests/` (`pytest` suite), `pyproject.toml`, `requirements.txt`, updated `.env.example`, `README.md`, and `docs/ARCHITECTURE.md`.
- **Dependencies:** Core runtime uses lightweight packages (`gradio`, `python-dotenv`, `httpx`, `pydantic`, `ollama`, `pytest`); heavy fine-tuning dependencies (`peft`, `transformers`, `datasets`, `bitsandbytes`, `accelerate`, `trl`) are isolated under optional extras so core setup remains fast and CPU-friendly.
