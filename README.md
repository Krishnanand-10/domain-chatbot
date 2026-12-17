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

## Project Structure

```text
domain-chatbot/
├── .gitignore
└── README.md
```

## Getting Started

1. **Pull and run a local instruct model (Ollama example):**
   ```bash
   ollama pull llama3.2:3b
   ollama serve
   ```

2. **Create a Python virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install gradio langchain langchain-community ollama
   ```

3. **Run the web app:**
   - Start your Gradio (`python app.py`) or Streamlit (`streamlit run app.py`) interface and open the local URL in your browser.

## Evaluation Focus

- **System Prompting:** Compare baseline vs. constrained system prompts for tone, domain adherence, and safe refusals on out-of-scope queries.
- **Fine-Tuning (Optional):** Compare prompt-only behaviour against a LoRA/QLoRA fine-tuned adapter on university FAQ data.
