"""Tests for evaluation harness, LoRA dry-run validation, and Gradio UI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import gradio as gr

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestEvaluationHarness:
    """Tests for scripts/evaluate.py in dry-run mode."""

    def test_run_evaluation_dry_run_and_metrics_structure(
        self, tmp_path: Path
    ) -> None:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from scripts.evaluate import EVAL_CASES, run_evaluation

        assert len(EVAL_CASES) >= 12
        results = run_evaluation(dry_run=True, output_path=tmp_path / "eval_report")
        assert isinstance(results, dict)
        assert "modes" in results
        assert "baseline" in results["modes"] and "constrained" in results["modes"]

        expected_metrics = {
            "domain_keyword_hit_rate",
            "refusal_accuracy",
            "polite_tone_rate",
            "avg_latency_ms",
        }
        for mode in ("baseline", "constrained"):
            metrics = results["modes"][mode]["metrics"]
            for key in expected_metrics:
                assert key in metrics, f"Missing metric '{key}' in {mode}"

    def test_evaluate_cli_dry_run(self, tmp_path: Path) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "evaluate.py"),
                "--dry-run",
                "--output",
                str(tmp_path / "eval_report"),
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


class TestFinetuneScript:
    """Tests for scripts/finetune_lora.py --dry-run."""

    def test_finetune_dry_run_validates_dataset(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "finetune_lora.py"),
                "--dry-run",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


class TestGradioUI:
    """Tests for app.create_app()."""

    def test_create_app_returns_gradio_blocks(self) -> None:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        import app
        from domain_chatbot.chat_service import UniversityChatService
        from domain_chatbot.config import Settings

        class _StubLLM:
            def chat(self, messages, model_name=None, temperature=None) -> str:
                return "Stub reply"

            def list_models(self) -> list[str]:
                return ["llama3.2:3b"]

            def health_check(self) -> bool:
                return False

        service = UniversityChatService(settings=Settings(), llm_client=_StubLLM())
        demo = app.create_app(service=service)
        assert isinstance(demo, gr.Blocks)
