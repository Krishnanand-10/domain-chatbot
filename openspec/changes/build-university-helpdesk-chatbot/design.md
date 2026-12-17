# Design

## Context

The repository is a greenfield Python project for **Case Study 2: Domain Chatbot** — a local university help-desk assistant ("UniDesk Assistant") powered by a small open-source instruct LLM served locally via Ollama (default `llama3.2:3b`). Developers work in local Python virtual environments across Linux/macOS/Windows without requiring cloud API keys or a GPU for core execution. All secrets (`.env`), model weights (`models/`, `lora_adapters/`, `*.gguf`), and runtime SQLite databases (`*.db`, `*.sqlite3`) are excluded via `.gitignore`.

Because small 3B-parameter local models are more susceptible to instruction drift, hallucination, and prompt injection than frontier models, the architecture combines structured system prompting, deterministic FAQ grounding, explicit multi-turn sliding-window memory, and deterministic pre-/post-generation safety guardrails.

## Goals / Non-Goals

**Goals:**
- Deliver a clean, modular Python package under `src/domain_chatbot/` with strict separation of concerns (`config`, `knowledge_base`, `prompts`, `memory`, `guardrails`, `llm_client`, `chat_service`).
- Run completely locally using Ollama (`http://localhost:11434`, default `llama3.2:3b`) with zero mandatory cloud API dependencies.
- Ground campus answers in a curated 25+ entry university FAQ JSON dataset across all five domains (admissions, fee deadlines, timetables, labs, events) using fast pure-Python TF-IDF/keyword retrieval.
- Enable clear A/B comparison between `baseline` and `constrained` system prompts via both the Gradio UI and `scripts/evaluate.py`.
- Enforce reliable safety and scope boundaries using layered guardrails (deterministic pattern/scope checks + constrained system prompt).
- Keep optional LoRA/QLoRA fine-tuning (`scripts/finetune_lora.py` + `data/finetune_dataset.jsonl`) decoupled from core runtime dependencies.
- Achieve fast, deterministic offline test coverage in `tests/` using mocked LLM backends.

**Non-Goals:**
- Live integration with external university ERP, student-information, or authentication systems.
- Vector database servers (Chroma, Qdrant, Pinecone) or heavy neural embedding downloads for a compact FAQ corpus.
- Committing trained LoRA adapter weights, GGUF binaries, or `.env` files to Git.
- Multi-user production deployment, cloud hosting, or RBAC.

## Decisions

### 1. Layered Orchestration Pipeline (`src/domain_chatbot/`)
Each user turn flows through a deterministic pipeline inside `UniversityChatService` (`chat_service.py`):
1. **Input Guardrail Check (`guardrails.py`):** In `constrained` mode, `SafetyGuardrails.check_input()` inspects the incoming user message for empty input, prompt-injection attempts, unsafe/harmful content, academic-dishonesty requests, or clear out-of-scope queries. Blocked requests immediately return a polite, persona-consistent `ChatResponse(blocked=True, ...)` without calling the LLM. In `baseline` mode, guardrails and FAQ injection are bypassed so evaluation accurately reflects raw unconstrained model behaviour.
2. **Knowledge Base Retrieval (`knowledge_base.py`):** In `constrained` mode, query `KnowledgeBase` using pure-Python TF-IDF and keyword overlap scoring (`top_k=3`, excluding zero-score matches) and format matched FAQs into a structured reference block.
3. **System Prompt Assembly (`prompts.py`):** Call `get_system_prompt(mode, kb_context)` to select either `BASELINE_SYSTEM_PROMPT` (`"You are a helpful assistant."`) or `CONSTRAINED_SYSTEM_PROMPT` ("UniDesk Assistant") augmented with retrieved FAQ context.
4. **Conversation Memory Retrieval (`memory.py`):** Fetch the session's chronological history from `ConversationMemory`, trimmed to the last `max_turns * 2` messages (`max_turns` user/assistant exchanges).
5. **Local LLM Inference (`llm_client.py`):** Send `[system_message, *history, user_message]` to Ollama's chat API (`/api/chat`, `stream: False`) via `OllamaClient` (`httpx`) with configured `model_name` and `temperature`. Catch connection/timeout/model-not-found errors via `LLMConnectionError` and surface actionable local setup guidance (e.g., `ollama serve` / `ollama pull llama3.2:3b`).
6. **Output Guardrail Check & Memory Update:** Run `SafetyGuardrails.check_output()` in `constrained` mode to prevent system-prompt leaks or harmful outputs, persist the user and assistant messages into `ConversationMemory`, and return a structured `ChatResponse` with reply text, `blocked`, `guardrail_reason`, `sources`, `prompt_mode`, and `turn_count`.

**Alternative considered:** Using LangChain chains/agents. Rejected in favor of plain Python modules because plain Python eliminates framework churn, keeps imports instantaneous, makes unit testing trivial, and makes prompt/memory/guardrail behaviour completely transparent for academic evaluation.

### 2. Pure-Python TF-IDF + Keyword Overlap Retrieval (`knowledge_base.py`)
`data/university_faq.json` contains 25+ curated FAQ records across five balanced categories (`admissions`, `fee_deadlines`, `timetables`, `labs`, `events`), each with `id`, `category`, `question`, `answer`, and `keywords`. `KnowledgeBase` resolves relative paths against CWD or project root, tokenizes queries/documents with stopword filtering, computes TF-IDF + keyword match boosts in standard-library Python, and returns ranked hits (`score > 0`).

**Alternative considered:** Sentence-transformers + FAISS. Rejected to avoid multi-hundred-MB model downloads and slow cold starts on CPU-only student laptops.

### 3. Dual-Backend Thread-Safe Memory (`memory.py`)
`ConversationMemory(max_turns=10, db_path=None)` uses an in-memory dictionary protected by `threading.Lock` by default, and switches to SQLite when `db_path` is provided (auto-creating parent directories and schema). Both backends share identical semantics for `add_message`, `get_history`, `clear`, `turn_count`, and `list_sessions`, guaranteeing strict chronological ordering and `max_turns * 2` sliding-window truncation.

### 4. Configuration Contract (`config.py`)
A `Settings` dataclass loads `.env` via `python-dotenv` (silently tolerating missing `.env`) and reads `OLLAMA_BASE_URL`, `MODEL_NAME`, `MAX_HISTORY_TURNS`, `GRADIO_SERVER_PORT`, `PROMPT_MODE`, `TEMPERATURE`, `HF_TOKEN`, `DB_PATH`, and `FAQ_PATH` with safe defaults (`llama3.2:3b`, `http://localhost:11434`, `10`, `7860`, `constrained`, `0.3`, `data/university_faq.json`).

### 5. Gradio Web UI (`app.py`)
Gradio (`gr.Blocks`) provides a single-command web UI (`python app.py`, exposing `create_app(service)` for testability) with:
- Multi-turn chat window bound to a unique per-browser-session `gr.State` UUID session ID
- Interactive selector to toggle between `constrained` (UniDesk Assistant) and `baseline` modes live
- Model selector dropdown populated from `OllamaClient.list_models()` (with fallback to `settings.model_name`)
- Ollama connection status badge and Reset/Clear conversation button (`service.reset_session(session_id)`)
- Clickable `gr.Examples` spanning admissions, fees, labs, events, and an out-of-scope guardrail test
- Subtle retrieved FAQ sources and guardrail status display

### 6. Evaluation Harness & Optional LoRA Fine-Tuning (`scripts/`)
- `scripts/evaluate.py`: Runs a curated 12+ case benchmark suite (in-domain FAQs, multi-turn follow-ups, out-of-scope requests, academic dishonesty, and prompt-injection tests) across `baseline` and `constrained` modes, computing metrics (`domain_keyword_hit_rate`, `refusal_accuracy`, `polite_tone_rate`, `avg_latency_ms`) and outputting a Markdown + JSON report to gitignored `outputs/`. Supports `--dry-run` with a deterministic mock LLM for offline/CI verification without Ollama running.
- `scripts/finetune_lora.py`: Optional CLI script using Hugging Face `transformers`, `peft` (LoRA/QLoRA), `datasets`, and `trl` (`SFTTrainer`) to fine-tune an instruct base model on `data/finetune_dataset.jsonl` and save adapters into gitignored `lora_adapters/`. Supports `--dry-run` validation and gracefully prints install instructions (`pip install -e ".[finetune]"`) if optional packages are absent.

## Risks / Trade-offs

- **Small-model variability (`llama3.2:3b`):** 3B models may still occasionally drift or give terse responses when phrasing is ambiguous. -> *Mitigation:* Pair constrained system prompting with deterministic pre-generation guardrails and top-3 FAQ context injection so factual campus policies come directly from the knowledge base.
- **Keyword/TF-IDF lexical mismatch:** Pure lexical search can miss synonyms not present in the FAQ text. -> *Mitigation:* Enrich each FAQ entry with a comprehensive `keywords` list covering student phrasing variations (e.g., "tuition", "late fee", "fine", "bursar").
- **Over-eager out-of-scope filtering:** Broad regex/keyword guardrails could accidentally block valid campus questions (e.g., a student asking about "medical certificate for exam absence" vs "medical diagnosis"). -> *Mitigation:* Prioritize university-domain allowlist signals and KB hit checks before triggering out-of-scope refusal, while always blocking explicit safety violations and prompt-injection patterns.
- **Ollama not running locally during testing:** Developers or CI pipelines may run tests without Ollama installed. -> *Mitigation:* Abstract LLM calls behind `LLMClient` protocol and mock it in `tests/` and `scripts/evaluate.py --dry-run`.
