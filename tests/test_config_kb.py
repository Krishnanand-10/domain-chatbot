"""Tests for configuration loading, KnowledgeBase retrieval, and dataset validity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from domain_chatbot.config import Settings
from domain_chatbot.knowledge_base import KnowledgeBase

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FAQ_PATH = PROJECT_ROOT / "data" / "university_faq.json"
FINETUNE_DATASET_PATH = PROJECT_ROOT / "data" / "finetune_dataset.jsonl"

EXPECTED_CATEGORIES = {
    "admissions",
    "fee_deadlines",
    "timetables",
    "labs",
    "events",
}


class TestSettings:
    """Tests for Settings.from_env()."""

    def test_defaults_when_env_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        env_keys = [
            "OLLAMA_BASE_URL",
            "MODEL_NAME",
            "MAX_HISTORY_TURNS",
            "GRADIO_SERVER_PORT",
            "PROMPT_MODE",
            "TEMPERATURE",
            "HF_TOKEN",
            "DB_PATH",
            "FAQ_PATH",
        ]
        for key in env_keys:
            monkeypatch.delenv(key, raising=False)

        settings = Settings.from_env()
        assert settings.ollama_base_url == "http://localhost:11434"
        assert settings.model_name == "llama3.2:3b"
        assert settings.max_history_turns == 10
        assert settings.gradio_server_port == 7860
        assert settings.prompt_mode == "constrained"
        assert settings.temperature == pytest.approx(0.3)
        assert settings.hf_token is None or settings.hf_token == ""
        assert settings.db_path is None or settings.db_path == ""
        assert settings.faq_path == "data/university_faq.json"

    def test_env_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11435")
        monkeypatch.setenv("MODEL_NAME", "qwen3:8b")
        monkeypatch.setenv("MAX_HISTORY_TURNS", "6")
        monkeypatch.setenv("GRADIO_SERVER_PORT", "8080")
        monkeypatch.setenv("PROMPT_MODE", "baseline")
        monkeypatch.setenv("TEMPERATURE", "0.7")
        monkeypatch.setenv("HF_TOKEN", "hf_test_token")
        monkeypatch.setenv("DB_PATH", "outputs/chat.db")
        monkeypatch.setenv("FAQ_PATH", "custom/faq.json")

        settings = Settings.from_env()
        assert settings.ollama_base_url == "http://127.0.0.1:11435"
        assert settings.model_name == "qwen3:8b"
        assert settings.max_history_turns == 6
        assert settings.gradio_server_port == 8080
        assert settings.prompt_mode == "baseline"
        assert settings.temperature == pytest.approx(0.7)
        assert settings.hf_token == "hf_test_token"
        assert settings.db_path == "outputs/chat.db"
        assert settings.faq_path == "custom/faq.json"


class TestKnowledgeBase:
    """Tests for KnowledgeBase loading, search, and formatting."""

    def test_loads_faq_and_all_five_categories_present(self) -> None:
        assert FAQ_PATH.exists(), f"Missing FAQ file: {FAQ_PATH}"
        kb = KnowledgeBase(FAQ_PATH)
        categories = set(kb.categories())
        assert EXPECTED_CATEGORIES.issubset(categories)

        with FAQ_PATH.open("r", encoding="utf-8") as fh:
            raw_entries = json.load(fh)
        assert isinstance(raw_entries, list)
        assert len(raw_entries) >= 25
        for entry in raw_entries:
            for field in ("id", "category", "question", "answer", "keywords"):
                assert field in entry

    def test_search_relevance_and_top_k(self) -> None:
        kb = KnowledgeBase(FAQ_PATH)

        results = kb.search("tuition fee payment deadline late fee", top_k=3)
        assert 1 <= len(results) <= 3
        scores = [r["score"] for r in results]
        assert all(score > 0 for score in scores)
        assert scores == sorted(scores, reverse=True)
        assert any(r["category"] == "fee_deadlines" for r in results)

        top_1 = kb.search("computer science lab timings", top_k=1)
        assert len(top_1) == 1
        assert top_1[0]["category"] == "labs"

    def test_search_excludes_zero_score_matches(self) -> None:
        kb = KnowledgeBase(FAQ_PATH)
        results = kb.search("zzzyyyxxx_nonexistent_token_99999", top_k=3)
        assert results == []

    def test_format_context_with_and_without_matches(self) -> None:
        kb = KnowledgeBase(FAQ_PATH)
        context = kb.format_context("admissions eligibility entrance exam", top_k=2)
        assert isinstance(context, str)
        assert len(context.strip()) > 0

        empty_context = kb.format_context("zzzyyyxxx_nonexistent_token_99999", top_k=2)
        assert empty_context == ""


class TestFinetuneDataset:
    """Tests for data/finetune_dataset.jsonl structure."""

    def test_valid_jsonl_structure(self) -> None:
        assert FINETUNE_DATASET_PATH.exists(), f"Missing dataset: {FINETUNE_DATASET_PATH}"
        lines = [
            line.strip()
            for line in FINETUNE_DATASET_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(lines) >= 30

        valid_roles = {"system", "user", "assistant"}
        for idx, line in enumerate(lines):
            record = json.loads(line)
            assert "messages" in record, f"Line {idx + 1} missing 'messages'"
            messages = record["messages"]
            assert isinstance(messages, list) and len(messages) >= 2
            for msg in messages:
                assert msg.get("role") in valid_roles
                assert isinstance(msg.get("content"), str) and msg["content"].strip()
            roles = [m["role"] for m in messages]
            assert "user" in roles and "assistant" in roles
