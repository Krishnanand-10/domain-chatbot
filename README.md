# Domain Chatbot — University Help-Desk Assistant

**Case Study 2:** A local conversational assistant with multi-turn memory, a defined persona, and safety guardrails, built using a small open-source LLM to evaluate how system prompts and fine-tuning change model behaviour.

## Objective & Scenario

- **Objective:** Build a conversational assistant with memory, a defined persona, and safety rules using a small open-source instruct LLM, and test how system prompts and fine-tuning alter its behaviour.
- **Scenario:** A university help-desk bot that answers student questions about **admissions, fee deadlines, timetables, labs, and events** in a polite and consistent tone.

## Models & Tools

- **Local LLM Serving:** Instruct LLM (e.g., Llama 3.2 3B, Phi-3 mini, or Gemma) served locally with [Ollama](https://ollama.com/) or [llama.cpp](https://github.com/ggerganov/llama.cpp)
- **Conversation Memory:** LangChain or plain Python message-history management
- **Fine-Tuning (Optional):** LoRA / QLoRA fine-tuning with Hugging Face PEFT
- **Web UI:** Gradio (`ChatInterface`) or Streamlit chat elements

## Repository Structure

```text
domain-chatbot/
├── .env.example        # Template for local environment variables
├── .gitignore          # Excludes venv, .env, model weights, caches, and logs
├── CONTRIBUTING.md     # Collaborator setup, workflow, and testing checklist
└── README.md           # Project overview and quickstart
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

```bash
python -m venv .venv
source .venv/bin/activate
pip install gradio langchain langchain-community ollama
```

### 3. Pull a Local Model

```bash
ollama pull llama3.2:3b
ollama serve
```

If using `llama.cpp` or Hugging Face PEFT instead of Ollama, place downloaded `.gguf` weights in `models/` or LoRA adapters in `lora_adapters/` (both are gitignored).

### 4. Run the Web App

Start your Gradio (`python app.py`) or Streamlit (`streamlit run app.py`) interface and open the local URL in your browser.

## What Is Gitignored (And How to Recreate It)

To keep the repository lightweight and secure, `.gitignore` excludes:

- **Secrets & Env:** `.env`, `.env.*` (use `.env.example` as your template), `.streamlit/secrets.toml`
- **Model Weights & Training Artifacts:** `*.gguf`, `*.bin`, `*.safetensors`, `*.pt`, `models/`, `checkpoints/`, `adapters/`, `lora_adapters/`, `hf_cache/`, `outputs/`
- **Runtime Caches & Logs:** `.venv/`, `__pycache__/`, `.gradio/`, `flagged/`, `logs/`, `*.db`, `*.sqlite3`

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full collaborator guide, branching workflow, and evaluation checklist.

## Evaluation Focus

- **System Prompting:** Compare baseline vs. constrained system prompts for tone, domain adherence, and safe refusals on out-of-scope queries.
- **Fine-Tuning (Optional):** Compare prompt-only behaviour against a LoRA/QLoRA fine-tuned adapter on university FAQ data.
