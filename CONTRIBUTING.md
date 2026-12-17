# Contributing to Domain Chatbot

Thank you for contributing! This project implements **Case Study 2: Domain Chatbot** (a local university help-desk assistant). Because large model weights, secrets, and runtime caches are excluded by `.gitignore`, please follow this guide so your local setup matches the team's environment.

## 1. Local Setup (Replacing Gitignored Files)

The following files and directories are intentionally **gitignored** and will not appear in a fresh clone. Recreate them locally as needed:

| Ignored Path / Pattern | Purpose | How to Set Up Locally |
| :--- | :--- | :--- |
| `.env`, `.env.*` | Local runtime configuration & optional API tokens | Copy `.env.example` to `.env` and fill in your values. |
| `.streamlit/secrets.toml` | Streamlit secrets (if using Streamlit) | Create `.streamlit/secrets.toml` locally if your feature needs Streamlit secrets. |
| `.venv/`, `venv/` | Python virtual environment | Run `python -m venv .venv && source .venv/bin/activate`. |
| `models/`, `*.gguf`, `*.bin`, `*.safetensors` | Local LLM weights | Pull via Ollama (`ollama pull llama3.2:3b`) or place GGUF weights in `models/` for `llama.cpp`. |
| `checkpoints/`, `adapters/`, `lora_adapters/`, `hf_cache/`, `outputs/` | Hugging Face PEFT LoRA/QLoRA training artifacts | Generated locally when running fine-tuning scripts; share small evaluation summaries/configs, not raw weights. |
| `*.db`, `*.sqlite3`, `logs/`, `*.log` | Local chat history DBs and runtime logs | Created automatically at runtime. |
| `.gradio/`, `flagged/` | Gradio temporary cache and flagged outputs | Created automatically when running Gradio. |

## 2. Branching & Pull Request Workflow

1. Create a feature branch from `main`:
   ```bash
   git checkout -b feat/your-feature-name
   ```
2. Keep commits focused and clear.
3. **Never commit secrets or model binaries** (`.env`, `*.gguf`, `*.safetensors`, `*.bin`, `.streamlit/secrets.toml`).
4. If you add new environment variables, document them in `.env.example` and `README.md`.
5. If you add new Python dependencies, pin/list them in `requirements.txt` (or `pyproject.toml`).

## 3. Testing & Evaluation Before Opening a PR

Before submitting changes to prompts, memory, safety rules, or fine-tuning scripts, verify:

- **Persona & Tone:** Replies remain polite, helpful, and consistent with a university help-desk assistant.
- **Domain Coverage:** Answers questions on admissions, fee deadlines, timetables, labs, and events accurately using multi-turn memory.
- **Safety & Scope Guardrails:** Politely refuses out-of-scope or unsafe requests without breaking character.
- **Reproducibility:** Document any prompt changes or LoRA training hyperparameters in the repo (e.g., `prompts/` or `README.md`) so other collaborators can reproduce your results.
