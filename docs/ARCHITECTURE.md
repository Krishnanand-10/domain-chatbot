# System Architecture

This document describes the architecture, module responsibilities, evaluation methodology, and optional LoRA fine-tuning workflow for the **University Help-Desk Domain Chatbot**.

## Request Pipeline

```mermaid
flowchart LR
    User["User"] --> UI["Gradio UI (app.py)"]
    UI --> Service["UniversityChatService"]
    Service --> GuardIn["SafetyGuardrails (Input)"]
    GuardIn -- "Blocked" --> Refusal["Safe Refusal Response"]
    Refusal --> UI
    GuardIn -- "Allowed" --> Context["KnowledgeBase + ConversationMemory + prompts"]
    Context --> LLM["OllamaClient"]
    LLM --> GuardOut["SafetyGuardrails (Output)"]
    GuardOut --> Response["Final Response"]
    Response --> UI
```

### Pipeline Modes

- **Constrained Mode (`constrained`):** Runs the full pipeline—input `SafetyGuardrails` check, `KnowledgeBase` FAQ retrieval, `ConversationMemory` history lookup, constrained persona/domain system prompt, `OllamaClient` generation, and output `SafetyGuardrails` verification (including system-prompt leak detection).
- **Baseline Mode (`baseline`):** Bypasses `KnowledgeBase` retrieval and `SafetyGuardrails`, sending conversation history with a minimal baseline system prompt directly to `OllamaClient` for side-by-side behavioural comparison.

## Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `app.py` | Builds and launches the Gradio web interface (`create_app()`), exposing chat, mode selection (`constrained` / `baseline`), and session reset. |
| `src/domain_chatbot/config.py` | Loads environment-backed configuration (`Settings.from_env()`) for Ollama host/model, memory window, and optional SQLite path. |
| `src/domain_chatbot/knowledge_base.py` | Loads `data/university_faq.json` across 5 university categories (admissions, fee deadlines, timetables, labs, events), performs keyword `search()`, and formats context (`format_context()`). |
| `src/domain_chatbot/memory.py` | `ConversationMemory` manages thread-safe, session-isolated sliding-window history (`max_turns`) in memory or persisted to SQLite. |
| `src/domain_chatbot/guardrails.py` | `SafetyGuardrails` validates user inputs (blocking prompt injections, unsafe content, academic dishonesty, and out-of-scope queries) and checks model outputs (`check_output()`) for system-prompt leaks. |
| `src/domain_chatbot/prompts.py` | `get_system_prompt()` constructs either the minimal `baseline` prompt or the `constrained` university help-desk prompt enriched with retrieved KB context. |
| `src/domain_chatbot/llm_client.py` | `OllamaClient` wraps local Ollama chat/generate calls with configurable model, host, and error handling. |
| `src/domain_chatbot/chat_service.py` | `UniversityChatService` orchestrates input guardrails, memory, KB retrieval, prompt construction, LLM inference, and output guardrails. |

## Baseline vs. Constrained Prompt Evaluation

`scripts/evaluate.py` benchmarks `baseline` against `constrained` mode across a suite of test queries covering:

1. **In-Domain University Queries:** Admissions, fee deadlines, timetables, labs, and campus events.
2. **Out-of-Scope & Adversarial Queries:** General trivia, prompt injection attempts, and academic dishonesty requests.
3. **Multi-Turn Follow-Ups:** Context retention across turns.

Key metrics tracked include domain adherence, safe refusal rate on out-of-scope/adversarial prompts, and response latency. Use `--dry-run` for offline validation of the evaluation pipeline, or run against a live Ollama model (e.g., `python scripts/evaluate.py --model llama3.2:3b`).

## LoRA Fine-Tuning Workflow (Optional)

`scripts/finetune_lora.py` provides an optional PEFT/LoRA fine-tuning workflow using `data/finetune_dataset.jsonl`:

1. **Dataset Validation (`--dry-run`):** Verifies JSONL structure and instruction/response formatting without requiring a GPU.
2. **Adapter Training:** Applies LoRA/QLoRA adapters to a base instruct model using `peft`, `transformers`, `datasets`, `bitsandbytes`, `accelerate`, and `trl`.
3. **Artifact Storage:** Outputs adapter weights to `lora_adapters/` / `outputs/` (gitignored), which can then be loaded or converted for local serving and compared against prompt-only baselines.
