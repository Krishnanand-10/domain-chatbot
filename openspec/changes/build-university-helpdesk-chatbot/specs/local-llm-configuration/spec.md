# Spec Delta

## Purpose

Provides environment-driven runtime configuration and local Ollama LLM serving so the university help-desk chatbot runs reliably on a local machine with configurable models and graceful failure handling.

## ADDED Requirements

### Requirement: Environment-driven configuration loading
The system MUST load runtime settings from environment variables and an optional local `.env` file, falling back to documented defaults when variables or `.env` are absent.

#### Scenario: Missing `.env` file uses safe defaults
- **WHEN** the application loads configuration without a `.env` file present and without overriding environment variables
- **THEN** the configuration defaults to Ollama URL `http://localhost:11434`, model `llama3.2:3b`, history window `10` turns, Gradio port `7860`, prompt mode `constrained`, temperature `0.3`, and FAQ path `data/university_faq.json`

#### Scenario: Environment variables override defaults
- **WHEN** environment variables such as `MODEL_NAME`, `OLLAMA_BASE_URL`, `MAX_HISTORY_TURNS`, `PROMPT_MODE`, `TEMPERATURE`, or `DB_PATH` are set
- **THEN** the loaded configuration reflects the overridden values with proper numeric and string types

### Requirement: Local Ollama chat inference
The system SHALL send chat message lists (system prompt, conversation history, and current user query) to the configured local Ollama server and return the assistant's generated text response.

#### Scenario: Successful local model response
- **WHEN** the local Ollama server is reachable and has the configured model installed
- **THEN** the chat client submits the full message sequence with the configured model and temperature and returns the generated assistant reply

#### Scenario: Unavailable Ollama backend or missing model
- **WHEN** the local Ollama server is unreachable, times out, or reports that the requested model is not pulled
- **THEN** the system raises or returns a clear, actionable error explaining how to start Ollama and pull the configured model rather than crashing with an opaque traceback

### Requirement: Backend health inspection
The system SHALL support checking whether the configured local Ollama service and model are available before or during interactive sessions.

#### Scenario: Health check reports server status
- **WHEN** a caller queries backend availability against the configured Ollama base URL
- **THEN** the system returns a clear availability indicator reflecting whether the server responds successfully
