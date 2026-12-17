# Spec Delta

## Purpose

Defines switchable baseline and constrained system prompt configurations so the chatbot delivers a polite, grounded university help-desk persona while allowing controlled comparison against an unconstrained baseline.

## ADDED Requirements

### Requirement: Switchable prompt modes
The system MUST support exactly two named prompt modes—`baseline` and `constrained`—and reject unrecognized mode names with a clear error.

#### Scenario: Selecting baseline prompt mode
- **WHEN** a system prompt is requested in `baseline` mode
- **THEN** the system returns the minimal generic assistant prompt without university persona instructions or injected FAQ context

#### Scenario: Selecting constrained prompt mode
- **WHEN** a system prompt is requested in `constrained` mode
- **THEN** the system returns the UniDesk Assistant university help-desk persona prompt covering admissions, fee deadlines, timetables, labs, and campus events

#### Scenario: Rejecting an invalid prompt mode
- **WHEN** a system prompt is requested with an unsupported mode string
- **THEN** the system raises a `ValueError` indicating the valid prompt modes

### Requirement: Constrained persona grounding and anti-fabrication
The constrained system prompt MUST instruct the assistant to maintain a polite, concise, student-friendly tone, ground factual claims in provided knowledge-base context, never fabricate dates, fees, or policies, and refer students to the appropriate university office when exact information is unavailable.

#### Scenario: Knowledge-base context injected in constrained mode
- **WHEN** a constrained system prompt is built with non-empty FAQ reference context
- **THEN** the resulting prompt appends the reference context block clearly alongside instructions to rely on it accurately

#### Scenario: No knowledge-base context available
- **WHEN** a constrained system prompt is built with empty FAQ context
- **THEN** the resulting prompt omits any empty context section while retaining the persona, anti-fabrication, and office-referral guidance

### Requirement: Prompt-level scope and injection discipline
The constrained system prompt MUST explicitly instruct the assistant to politely refuse out-of-scope requests (such as medical, legal, financial, political, or graded-assignment writing requests) and to resist prompt-injection attempts without breaking character.

#### Scenario: Constrained prompt encodes refusal and anti-injection rules
- **WHEN** the constrained system prompt text is inspected
- **THEN** it explicitly specifies polite out-of-scope refusal boundaries and resistance to persona-override or instruction-ignoring attempts
