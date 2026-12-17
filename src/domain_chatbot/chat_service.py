"""Core chat orchestration service for the UniDesk University Help-Desk Chatbot."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import Settings
from .guardrails import SafetyGuardrails
from .knowledge_base import KnowledgeBase
from .llm_client import LLMClient, OllamaClient
from .memory import ConversationMemory
from .prompts import PROMPT_MODES, get_system_prompt

_DEFAULT_INPUT_REFUSAL = (
    "I'm sorry, I can only assist with university help-desk inquiries such as "
    "admissions, fee deadlines, timetables, campus labs, and university events."
)
_DEFAULT_OUTPUT_REFUSAL = (
    "I'm sorry, I cannot share that response. Please feel free to ask a "
    "university help-desk question and I will be glad to help."
)


@dataclass
class ChatResponse:
    """Structured result returned by `UniversityChatService.reply`."""

    reply: str
    blocked: bool
    guardrail_reason: str | None
    sources: list[dict[str, Any]] = field(default_factory=list)
    prompt_mode: str = "constrained"
    turn_count: int = 0


class UniversityChatService:
    """Orchestrates guardrails, KB retrieval, memory, prompts, and LLM calls."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_client: LLMClient | None = None,
        memory: ConversationMemory | None = None,
        guardrails: SafetyGuardrails | None = None,
        kb: KnowledgeBase | None = None,
    ) -> None:
        self.settings: Settings = settings or Settings.from_env()
        self.llm_client: LLMClient = llm_client or OllamaClient(
            base_url=self.settings.ollama_base_url,
            model_name=self.settings.model_name,
            temperature=self.settings.temperature,
        )
        self.memory: ConversationMemory = memory or ConversationMemory(
            max_turns=self.settings.max_history_turns,
            db_path=self.settings.db_path,
        )
        self.guardrails: SafetyGuardrails = guardrails or SafetyGuardrails()
        self.kb: KnowledgeBase = kb or KnowledgeBase(faq_path=self.settings.faq_path)

    def reply(
        self,
        session_id: str,
        user_message: str,
        prompt_mode: str | None = None,
        model_name: str | None = None,
    ) -> ChatResponse:
        """Process a user message and return a structured `ChatResponse`."""
        active_mode = prompt_mode or self.settings.prompt_mode
        if active_mode not in PROMPT_MODES:
            valid = ", ".join(PROMPT_MODES)
            raise ValueError(
                f"Unknown prompt mode {active_mode!r}. Expected one of: {valid}."
            )

        sources: list[dict[str, Any]] = []
        kb_context = ""

        if active_mode == "constrained":
            input_check = self.guardrails.check_input(user_message)
            if not input_check.allowed:
                refusal = input_check.refusal_message or _DEFAULT_INPUT_REFUSAL
                if user_message and user_message.strip():
                    self.memory.add_message(session_id, "user", user_message)
                    self.memory.add_message(session_id, "assistant", refusal)
                return ChatResponse(
                    reply=refusal,
                    blocked=True,
                    guardrail_reason=input_check.reason,
                    sources=[],
                    prompt_mode=active_mode,
                    turn_count=self.memory.turn_count(session_id),
                )

            sources = self.kb.search(user_message)
            kb_context = self.kb.format_context(user_message)
            system_prompt = get_system_prompt(mode="constrained", kb_context=kb_context)
        else:
            system_prompt = get_system_prompt(mode="baseline")

        history = self.memory.get_history(session_id)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": user_message},
        ]

        assistant_reply = self.llm_client.chat(messages, model_name=model_name)

        blocked = False
        guardrail_reason: str | None = None
        if active_mode == "constrained":
            output_check = self.guardrails.check_output(assistant_reply)
            if not output_check.allowed:
                blocked = True
                guardrail_reason = output_check.reason
                assistant_reply = (
                    output_check.refusal_message or _DEFAULT_OUTPUT_REFUSAL
                )

        self.memory.add_message(session_id, "user", user_message)
        self.memory.add_message(session_id, "assistant", assistant_reply)

        return ChatResponse(
            reply=assistant_reply,
            blocked=blocked,
            guardrail_reason=guardrail_reason,
            sources=sources,
            prompt_mode=active_mode,
            turn_count=self.memory.turn_count(session_id),
        )

    def reset_session(self, session_id: str) -> None:
        """Clear all stored conversation history for `session_id`."""
        self.memory.clear(session_id)
