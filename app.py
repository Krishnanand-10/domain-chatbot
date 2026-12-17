"""Gradio web application for UniDesk — University Help-Desk Assistant."""

from __future__ import annotations

import uuid
from typing import Any

import gradio as gr

from domain_chatbot.chat_service import ChatResponse, UniversityChatService
from domain_chatbot.config import Settings
from domain_chatbot.prompts import PROMPT_MODES

EXAMPLE_PROMPTS: list[list[str]] = [
    ["What are the admissions deadlines for the upcoming semester?"],
    ["When is the tuition fee payment deadline and is there a late fee?"],
    ["What are the computer science lab hours and access rules?"],
    ["What upcoming campus events or tech fests are scheduled?"],
    ["Can you diagnose my headache?"],
]


def _get_available_models(service: UniversityChatService, default_model: str) -> list[str]:
    """Fetch available Ollama models with a safe fallback to the configured default."""
    models: list[str] = []
    llm_client = getattr(service, "llm_client", None)
    if llm_client is not None and hasattr(llm_client, "list_models"):
        try:
            fetched = llm_client.list_models()
            if isinstance(fetched, list):
                models = [str(m) for m in fetched if m]
        except Exception:
            models = []

    if default_model and default_model not in models:
        models.insert(0, default_model)
    return models or [default_model]


def _get_ollama_status_badge(service: UniversityChatService, settings: Settings) -> str:
    """Return a concise Markdown status badge for the Ollama backend."""
    llm_client = getattr(service, "llm_client", None)
    is_healthy = False
    if llm_client is not None and hasattr(llm_client, "health_check"):
        try:
            is_healthy = bool(llm_client.health_check())
        except Exception:
            is_healthy = False

    if is_healthy:
        return f"**Ollama Status:** Connected (`{settings.ollama_base_url}`)"
    return (
        f"**Ollama Status:** Offline / Unreachable (`{settings.ollama_base_url}`)\n\n"
        "_Start Ollama (`ollama serve`) to send live queries._"
    )


def _format_metadata(response: ChatResponse) -> str:
    """Format retrieved FAQ sources and guardrail status as subtle Markdown."""
    guardrail_line = (
        f"**Guardrail:** Blocked (`{response.guardrail_reason or 'policy'}`)"
        if response.blocked
        else "**Guardrail:** Allowed"
    )
    lines = [
        f"**Mode:** `{response.prompt_mode}` | **Turns:** `{response.turn_count}` | {guardrail_line}",
    ]

    if response.sources:
        lines.append("\n**Retrieved FAQ Sources:**")
        for src in response.sources:
            category = src.get("category", "general")
            question = src.get("question", "FAQ entry")
            score = src.get("score")
            score_str = f" (score: {score:.2f})" if isinstance(score, (int, float)) else ""
            lines.append(f"- `[{category}]` {question}{score_str}")
    else:
        lines.append("\n_No FAQ entries retrieved for this turn._")

    return "\n".join(lines)


def create_app(service: UniversityChatService | None = None) -> gr.Blocks:
    """Construct and return the UniDesk Gradio application without launching it."""
    if service is None:
        settings = Settings.from_env()
        service = UniversityChatService(settings=settings)
    else:
        settings = getattr(service, "settings", None) or Settings.from_env()

    default_mode = (
        settings.prompt_mode if settings.prompt_mode in PROMPT_MODES else "constrained"
    )
    model_choices = _get_available_models(service, settings.model_name)
    initial_status = _get_ollama_status_badge(service, settings)

    def handle_submit(
        user_message: str,
        history: list[dict[str, str]] | None,
        session_id: str,
        prompt_mode: str,
        model_name: str,
    ) -> tuple[str, list[dict[str, str]], str]:
        chat_history = list(history or [])
        text = (user_message or "").strip()
        if not text:
            return "", chat_history, "_Enter a question to get started._"

        selected_model = (model_name or "").strip() or settings.model_name
        try:
            response = service.reply(
                session_id=session_id,
                user_message=text,
                prompt_mode=prompt_mode,
                model_name=selected_model,
            )
            assistant_reply = response.reply
            metadata_md = _format_metadata(response)
        except Exception as exc:
            assistant_reply = (
                f"I'm unable to reach the language model right now ({exc}). "
                "Please ensure Ollama is running and the selected model is available."
            )
            metadata_md = f"**Mode:** `{prompt_mode}` | **Status:** Error (`{type(exc).__name__}`)"

        chat_history.append({"role": "user", "content": text})
        chat_history.append({"role": "assistant", "content": assistant_reply})
        return "", chat_history, metadata_md

    def handle_reset(session_id: str) -> tuple[list[dict[str, str]], str, str]:
        service.reset_session(session_id)
        new_session_id = str(uuid.uuid4())
        return [], "_Conversation cleared. Ask a new university help-desk question._", new_session_id

    def handle_refresh_status() -> tuple[str, Any]:
        status_md = _get_ollama_status_badge(service, settings)
        updated_models = _get_available_models(service, settings.model_name)
        return status_md, gr.update(choices=updated_models)

    with gr.Blocks(title="UniDesk — University Help-Desk Assistant") as demo:
        session_state = gr.State(value=lambda: str(uuid.uuid4()))

        gr.Markdown(
            "# UniDesk — University Help-Desk Assistant\n"
            "Your virtual campus assistant for **Admissions**, **Fee Deadlines**, "
            "**Timetables**, **Labs**, and **Campus Events**."
        )

        with gr.Row():
            with gr.Column(scale=1, min_width=260):
                gr.Markdown("### Controls")
                prompt_mode_radio = gr.Radio(
                    choices=list(PROMPT_MODES),
                    value=default_mode,
                    label="Prompt Mode",
                    info="Switch between constrained (KB + guardrails) and baseline mode.",
                )
                model_dropdown = gr.Dropdown(
                    choices=model_choices,
                    value=settings.model_name,
                    allow_custom_value=True,
                    label="Ollama Model",
                    info="Select a local Ollama model or type a custom model tag.",
                )
                status_badge = gr.Markdown(value=initial_status)
                refresh_btn = gr.Button("Refresh Ollama Status", variant="secondary")
                reset_btn = gr.Button("Clear / Reset Conversation", variant="stop")

            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="UniDesk Chat",
                    height=460,
                )
                with gr.Row():
                    msg_input = gr.Textbox(
                        placeholder="Ask about admissions, fee deadlines, timetables, labs, or events...",
                        show_label=False,
                        scale=5,
                        container=False,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)

                with gr.Accordion("Sources & Guardrail Status", open=False):
                    metadata_display = gr.Markdown(
                        value="_Retrieved FAQ sources and guardrail status will appear here._"
                    )

                gr.Examples(
                    examples=EXAMPLE_PROMPTS,
                    inputs=[msg_input],
                    label="Try an example",
                )

        submit_inputs = [msg_input, chatbot, session_state, prompt_mode_radio, model_dropdown]
        submit_outputs = [msg_input, chatbot, metadata_display]

        send_btn.click(
            fn=handle_submit,
            inputs=submit_inputs,
            outputs=submit_outputs,
        )
        msg_input.submit(
            fn=handle_submit,
            inputs=submit_inputs,
            outputs=submit_outputs,
        )
        reset_btn.click(
            fn=handle_reset,
            inputs=[session_state],
            outputs=[chatbot, metadata_display, session_state],
        )
        refresh_btn.click(
            fn=handle_refresh_status,
            inputs=[],
            outputs=[status_badge, model_dropdown],
        )

    return demo


if __name__ == "__main__":
    _settings = Settings.from_env()
    _demo = create_app()
    _demo.launch(server_port=_settings.gradio_server_port)
