# Spec Delta

## Purpose

Delivers a reproducible evaluation harness to measure how system prompting and guardrails alter model behavior relative to a baseline, alongside a curated instruction dataset and optional LoRA/QLoRA fine-tuning pipeline.

## ADDED Requirements

### Requirement: Baseline versus constrained evaluation harness
The system MUST provide a CLI evaluation script (`scripts/evaluate.py`) that executes a standardized suite of in-domain FAQ, multi-turn follow-up, out-of-scope, and prompt-injection test cases against both `baseline` and `constrained` modes and outputs a structured comparison summary.

#### Scenario: Running comparative evaluation report
- **WHEN** an evaluator runs `scripts/evaluate.py` against either a live Ollama backend or `--dry-run` mode
- **THEN** the script evaluates all benchmark cases in both `baseline` and `constrained` modes, computes domain-grounding and refusal/safety metrics, and prints or saves a structured comparison report

### Requirement: Curated university instruction fine-tuning dataset
The system MUST include a valid JSONL instruction dataset at `data/finetune_dataset.jsonl` containing at least 30 chat-format training examples (`messages` arrays with `system`, `user`, and `assistant` turns) covering in-domain FAQs, multi-turn follow-ups, and polite out-of-scope refusals.

#### Scenario: Validating fine-tuning JSONL dataset structure
- **WHEN** `data/finetune_dataset.jsonl` is parsed line by line
- **THEN** every line is valid JSON containing a `messages` list of role/content dictionaries, with at least 30 examples spanning in-domain, multi-turn, and refusal scenarios

### Requirement: Optional PEFT LoRA fine-tuning script
The system SHALL provide an optional CLI fine-tuning script (`scripts/finetune_lora.py`) that supports configuring base model, dataset path, LoRA hyperparameters, and output directory inside gitignored `lora_adapters/`, while failing gracefully with installation guidance if optional fine-tuning packages are not installed.

#### Scenario: Optional fine-tuning dependencies missing
- **WHEN** a user invokes `scripts/finetune_lora.py` in a core environment without optional PEFT/transformers packages installed
- **THEN** the script exits cleanly with a clear message instructing how to install the optional `finetune` extras rather than raising an unhandled import crash

#### Scenario: Dry-run validation of training configuration
- **WHEN** a user runs `scripts/finetune_lora.py --dry-run` (or `--help`)
- **THEN** the script validates CLI flags and dataset availability without downloading model weights or modifying tracked repository files
