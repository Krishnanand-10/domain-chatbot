# Tasks

## 1. Configuration, Packaging, and Local LLM Client

- [x] 1.1 Create `pyproject.toml`, `requirements.txt`, and update `.env.example` with core runtime dependencies (`gradio`, `python-dotenv`, `httpx`, `pydantic`, `ollama`, `pytest`) and optional `[finetune]` extras (`peft`, `transformers`, `datasets`, `bitsandbytes`, `accelerate`, `trl`).
- [x] 1.2 Implement `src/domain_chatbot/__init__.py` and `src/domain_chatbot/config.py` with `Settings` dataclass and `Settings.from_env()` supporting Ollama defaults (`llama3.2:3b`, `http://localhost:11434`), memory window, Gradio port, prompt mode, temperature, optional DB path, and FAQ path.
- [x] 1.3 Implement `src/domain_chatbot/llm_client.py` providing an Ollama chat client with configurable base URL, model, temperature, health check, and actionable error messages for unreachable server or missing model states.

## 2. University FAQ Knowledge Base & Retrieval

- [x] 2.1 Author `data/university_faq.json` with at least 25 realistic university help-desk FAQ entries evenly distributed across `admissions`, `fee_deadlines`, `timetables`, `labs`, and `events`.
- [x] 2.2 Implement `src/domain_chatbot/knowledge_base.py` with `KnowledgeBase` supporting relative path resolution, pure-Python TF-IDF/keyword `search(query, top_k=3)`, `format_context(query, top_k=3)`, and `categories()`.

## 3. Multi-Turn Conversation Memory

- [x] 3.1 Implement `src/domain_chatbot/memory.py` with thread-safe `ConversationMemory(max_turns=10, db_path=None)` supporting in-memory storage and optional SQLite persistence.
- [x] 3.2 Implement `add_message`, `get_history` (sliding window capped at `max_turns * 2`), `clear`, `turn_count`, and `list_sessions` with strict role validation.

## 4. System Prompts & Persona

- [x] 4.1 Implement `src/domain_chatbot/prompts.py` defining `PROMPT_MODES`, `BASELINE_SYSTEM_PROMPT`, `CONSTRAINED_SYSTEM_PROMPT` ("UniDesk Assistant"), `get_system_prompt(mode, kb_context)`, and `list_prompt_modes()`.
- [x] 4.2 Ensure constrained prompt enforces polite tone, five-domain campus scope, FAQ grounding, anti-fabrication/office referrals, out-of-scope refusals, and prompt-injection resistance.

## 5. Safety & Scope Guardrails and Chatbot Orchestrator

- [x] 5.1 Implement `src/domain_chatbot/guardrails.py` with input and output guardrail checks covering prompt injection, unsafe/harmful content, academic dishonesty, and clearly out-of-scope queries with polite in-character refusals.
- [x] 5.2 Implement `src/domain_chatbot/chat_service.py` (`UniversityChatService`, `ChatResponse`) orchestrating guardrails, FAQ retrieval, prompt assembly, conversation memory, and LLM inference across both `constrained` and `baseline` modes.

## 6. Gradio Web UI

- [x] 6.1 Implement `app.py` (exposing `create_app()`) with a Gradio chat interface supporting per-session multi-turn history, live `constrained` vs `baseline` prompt mode switching, model selector dropdown, Ollama status badge, session clear/reset, clickable sample university & out-of-scope prompts, and friendly Ollama error feedback.
- [x] 6.2 Verify `app.py` builds cleanly without launching blocking network listeners during import/smoke checks.

## 7. Evaluation Harness & Optional LoRA Fine-Tuning

- [x] 7.1 Author `data/finetune_dataset.jsonl` with at least 30 chat-format training examples covering in-domain FAQs, multi-turn follow-ups, and polite out-of-scope refusals.
- [x] 7.2 Implement `scripts/evaluate.py` to compare `baseline` vs `constrained` modes across in-domain, multi-turn, out-of-scope, academic-dishonesty, and prompt-injection benchmarks, supporting both live Ollama and `--dry-run` offline execution.
- [x] 7.3 Implement `scripts/finetune_lora.py` for optional Hugging Face PEFT LoRA/QLoRA fine-tuning on `data/finetune_dataset.jsonl` saving adapters under gitignored `lora_adapters/`, with `--dry-run` validation and clear messaging when optional `finetune` deps are absent.

## 8. Automated Test Suite & Documentation

- [x] 8.1 Create offline `pytest` tests in `tests/` covering `config`, `knowledge_base`, `memory` (in-memory + SQLite + concurrency), `prompts`, `guardrails`, mocked `UniversityChatService` orchestration, data schema integrity, `app.create_app()`, and evaluation utilities.
- [x] 8.2 Update `README.md` and create `docs/ARCHITECTURE.md` with accurate setup, architecture, usage, evaluation, OpenSpec, and optional LoRA fine-tuning instructions.
- [x] 8.3 Run full `pytest` suite and `openspec validate --strict --all` to confirm all tests and specifications pass cleanly.
