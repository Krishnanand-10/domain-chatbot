"""Local LLM client abstraction and Ollama HTTP implementation."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import httpx


class LLMConnectionError(RuntimeError):
    """Raised when the local LLM backend is unreachable or returns an error."""


@runtime_checkable
class LLMClient(Protocol):
    """Protocol for chat-capable LLM backends."""

    def chat(
        self,
        messages: list[dict[str, str]],
        model_name: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """Send chat messages to the model and return the assistant reply text."""
        ...


class OllamaClient:
    """HTTP client for a local Ollama server (`/api/chat` and `/api/tags`)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model_name: str = "llama3.2:3b",
        temperature: float = 0.3,
        timeout: float = 60.0,
    ) -> None:
        self.base_url: str = base_url.rstrip("/")
        self.model_name: str = model_name
        self.temperature: float = temperature
        self.timeout: float = timeout

    def chat(
        self,
        messages: list[dict[str, str]],
        model_name: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """Send a non-streaming chat completion request to Ollama."""
        active_model = model_name or self.model_name
        active_temp = self.temperature if temperature is None else temperature

        url = f"{self.base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": active_model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": active_temp},
        }

        try:
            response = httpx.post(url, json=payload, timeout=self.timeout)
        except httpx.ConnectError as exc:
            raise LLMConnectionError(
                f"Unable to connect to Ollama at {self.base_url}. "
                "Ensure Ollama is running (e.g., `ollama serve`)."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMConnectionError(
                f"Ollama request to {url} timed out after {self.timeout:.1f}s "
                f"for model '{active_model}'."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMConnectionError(
                f"HTTP error while communicating with Ollama at {url}: {exc}"
            ) from exc

        if response.status_code >= 400:
            detail = self._extract_error_detail(response)
            if response.status_code == 404 or "not found" in detail.lower():
                raise LLMConnectionError(
                    f"Ollama model '{active_model}' was not found ({detail}). "
                    f"Pull it first with: `ollama pull {active_model}`."
                )
            raise LLMConnectionError(
                f"Ollama returned HTTP {response.status_code} for model "
                f"'{active_model}': {detail}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMConnectionError(
                f"Ollama returned invalid JSON from {url}."
            ) from exc

        if isinstance(data, dict) and data.get("error"):
            err_msg = str(data["error"])
            if "not found" in err_msg.lower():
                raise LLMConnectionError(
                    f"Ollama model '{active_model}' was not found ({err_msg}). "
                    f"Pull it first with: `ollama pull {active_model}`."
                )
            raise LLMConnectionError(f"Ollama API error: {err_msg}")

        message = data.get("message") if isinstance(data, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise LLMConnectionError(
                f"Unexpected Ollama response format from {url}: missing 'message.content'."
            )

        return content

    def list_models(self) -> list[str]:
        """Return locally installed Ollama model names, or `[]` if unreachable."""
        url = f"{self.base_url}/api/tags"
        try:
            response = httpx.get(url, timeout=min(self.timeout, 10.0))
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError):
            return []

        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list):
            return []

        return [
            str(entry["name"])
            for entry in models
            if isinstance(entry, dict) and entry.get("name")
        ]

    def health_check(self) -> bool:
        """Return True if the Ollama server responds cleanly to `/api/tags`."""
        url = f"{self.base_url}/api/tags"
        try:
            response = httpx.get(url, timeout=min(self.timeout, 5.0))
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        try:
            payload = response.json()
            if isinstance(payload, dict) and payload.get("error"):
                return str(payload["error"])
        except ValueError:
            pass
        text = response.text.strip()
        return text or response.reason_phrase or "Unknown error"
