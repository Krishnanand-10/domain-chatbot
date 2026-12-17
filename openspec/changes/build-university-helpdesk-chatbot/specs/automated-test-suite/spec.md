# Spec Delta

## Purpose

Establishes an automated offline `pytest` suite (`tests/`) that verifies every core module and integration path deterministically without requiring a running Ollama server, GPU, or network access.

## ADDED Requirements

### Requirement: Offline unit test coverage across core modules
The system MUST provide automated `pytest` tests covering configuration loading, FAQ knowledge-base search and formatting, in-memory and SQLite conversation memory with sliding-window trimming, prompt mode selection, and input/output safety guardrails.

#### Scenario: Running the full test suite offline
- **WHEN** a developer runs `pytest` inside the configured virtual environment without Ollama running
- **THEN** all unit and integration tests execute deterministically and pass without making live network calls

### Requirement: Mocked end-to-end chatbot orchestration tests
The test suite MUST verify the end-to-end chatbot pipeline (guardrail check, FAQ retrieval, prompt assembly, memory persistence, LLM client call, and error handling) using a mocked LLM client across both `baseline` and `constrained` modes.

#### Scenario: Multi-turn constrained and baseline integration tests
- **WHEN** mocked end-to-end tests send in-domain, follow-up, out-of-scope, and prompt-injection queries through the chatbot orchestrator
- **THEN** the tests verify that constrained mode grounds answers with FAQ context, retains multi-turn history, and blocks disallowed prompts, while baseline mode forwards raw queries without constrained guardrails

### Requirement: Dataset and evaluation smoke verification
The test suite SHALL validate the schema integrity of `data/university_faq.json` and `data/finetune_dataset.jsonl` as well as core scoring/reporting behavior of the evaluation harness.

#### Scenario: Data integrity checks catch malformed entries
- **WHEN** the test suite inspects `data/university_faq.json` and `data/finetune_dataset.jsonl`
- **THEN** it asserts minimum entry counts, required keys, valid categories, and valid JSONL chat message formatting
