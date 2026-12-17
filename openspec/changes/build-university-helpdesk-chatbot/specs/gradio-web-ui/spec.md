# Spec Delta

## Purpose

Provides an interactive local Gradio web interface (`app.py`) enabling students and evaluators to chat with the university help-desk assistant across multiple turns, compare prompt modes, and reset sessions cleanly.

## ADDED Requirements

### Requirement: Interactive multi-turn Gradio chat interface
The system MUST expose a runnable Gradio web application at `app.py` that renders a multi-turn chat interface bound to per-session conversation memory and serves on the configured `GRADIO_SERVER_PORT`.

#### Scenario: Student conducts a multi-turn conversation in the UI
- **WHEN** a user sends an initial university question and a follow-up question in the Gradio chat interface
- **THEN** the interface displays both turns in order and forwards prior session turns to the chatbot backend so follow-up references resolve coherently

### Requirement: Live prompt-mode switching and session controls
The web interface SHALL allow users to switch between `constrained` and `baseline` prompt modes and clear or reset the active conversation history from the UI.

#### Scenario: Switching between constrained and baseline modes
- **WHEN** the user changes the prompt mode selector between `constrained` and `baseline`
- **THEN** subsequent messages are processed using the selected mode and the UI displays the active mode clearly

#### Scenario: Clearing conversation history
- **WHEN** the user triggers the clear/reset conversation control
- **THEN** both the visible chat transcript and the backing session memory for that session are cleared

### Requirement: Quick-start examples and resilient error display
The web interface SHALL present clickable sample prompts covering the five university domains plus an out-of-scope test query, and display friendly status messages if the local Ollama service is unavailable.

#### Scenario: Ollama server is offline when sending a UI message
- **WHEN** a user submits a message in the Gradio UI while Ollama is not running
- **THEN** the UI displays a clear, non-crashing assistant message instructing the user how to start Ollama and pull the configured model
