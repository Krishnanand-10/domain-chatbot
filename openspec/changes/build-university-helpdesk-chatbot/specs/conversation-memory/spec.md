# Spec Delta

## Purpose

Provides thread-safe multi-turn conversation memory per chat session with a configurable sliding window and optional SQLite persistence so follow-up questions preserve context without exceeding model limits.

## ADDED Requirements

### Requirement: Session-isolated chronological history
The system MUST store messages per session identifier in chronological order, validating that every message role is one of `user`, `assistant`, or `system`, and keeping distinct sessions isolated from each other.

#### Scenario: Multi-turn messages preserved in order
- **WHEN** alternating `user` and `assistant` messages are recorded under a session identifier
- **THEN** retrieving that session's history returns those messages in exact insertion order without leaking messages from other sessions

#### Scenario: Invalid message role rejected
- **WHEN** a caller attempts to record a message with a role outside `user`, `assistant`, and `system`
- **THEN** the memory component raises a validation error and does not persist the invalid entry

### Requirement: Configurable sliding-window retention
The system SHALL enforce a sliding window of `max_turns` exchanges, returning at most the most recent `max_turns * 2` messages for any session and accurately reporting the retained turn count.

#### Scenario: History trimmed to sliding window
- **WHEN** more than `max_turns` user/assistant exchanges are appended to a session
- **THEN** retrieving history returns only the most recent `max_turns * 2` messages in chronological order and drops older turns

#### Scenario: Clearing a session resets its history
- **WHEN** a session is cleared
- **THEN** its retrieved history becomes empty and its retained turn count becomes `0` while other sessions remain intact

### Requirement: Optional SQLite persistence and thread safety
The system SHALL support default in-memory storage as well as optional SQLite file persistence that automatically creates parent directories and schema, while remaining safe under concurrent multi-threaded access.

#### Scenario: SQLite persistence survives re-initialization
- **WHEN** messages are written to a memory instance configured with a SQLite file path and a new instance is initialized with the same file path
- **THEN** the previously stored session list and message history are restored intact

#### Scenario: Concurrent writes across threads
- **WHEN** multiple threads concurrently append and read messages across sessions
- **THEN** all writes complete without database locking errors or corrupted history ordering
