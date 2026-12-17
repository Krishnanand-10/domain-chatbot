#!/usr/bin/env python3
"""Optional Hugging Face PEFT LoRA / QLoRA fine-tuning script for UniDesk.

Targets ``data/finetune_dataset.jsonl`` (OpenAI-style chat ``{"messages": [...]}``
format) and saves LoRA adapter weights to ``lora_adapters/`` (gitignored).

Use ``--dry-run`` to validate the JSONL dataset format and inspect the training
configuration without requiring PyTorch, PEFT, Transformers, or a GPU.

Usage examples:
    python scripts/finetune_lora.py --dry-run
    python scripts/finetune_lora.py --base-model meta-llama/Llama-3.2-3B-Instruct --use-qlora
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

# Ensure `src/` is importable even if run directly without editable install.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from domain_chatbot.config import Settings

VALID_ROLES = {"system", "user", "assistant"}
INSTALL_HINT = (
    "Missing optional fine-tuning dependencies. Install them with:\n"
    '    pip install -e ".[finetune]"\n'
    "Note: PyTorch (torch) with CUDA/ROCm/CPU support should also be installed "
    "for your platform."
)


def resolve_dataset_path(dataset_path: str | Path) -> Path:
    """Resolve a dataset path against CWD first, then the repository root."""
    candidate = Path(dataset_path)
    if candidate.exists():
        return candidate.resolve()
    project_candidate = PROJECT_ROOT / candidate
    if project_candidate.exists():
        return project_candidate.resolve()
    return candidate


def validate_dataset(dataset_path: str | Path) -> dict[str, Any]:
    """Validate chat-format JSONL dataset and return summary statistics.

    Each non-empty line must be a JSON object with a ``messages`` list of
    ``{"role": ..., "content": ...}`` dicts containing at least one ``user``
    and one ``assistant`` turn.
    """
    resolved = resolve_dataset_path(dataset_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset file not found: {resolved}")

    num_examples = 0
    total_messages = 0
    multi_turn_examples = 0
    roles_seen: set[str] = set()

    with resolved.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc

            if not isinstance(record, dict) or "messages" not in record:
                raise ValueError(f"Line {line_no} must be a JSON object with a 'messages' key.")

            messages = record["messages"]
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(
                    f"Line {line_no}: 'messages' must be a list with at least 2 entries."
                )

            user_turns = 0
            assistant_turns = 0
            for msg_idx, msg in enumerate(messages):
                if not isinstance(msg, dict):
                    raise ValueError(f"Line {line_no}, message {msg_idx} must be a JSON object.")
                role = msg.get("role")
                content = msg.get("content")
                if role not in VALID_ROLES:
                    raise ValueError(
                        f"Line {line_no}, message {msg_idx}: invalid role {role!r}; "
                        f"expected one of {sorted(VALID_ROLES)}."
                    )
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(
                        f"Line {line_no}, message {msg_idx}: 'content' must be a non-empty string."
                    )
                roles_seen.add(role)
                if role == "user":
                    user_turns += 1
                elif role == "assistant":
                    assistant_turns += 1

            if user_turns < 1 or assistant_turns < 1:
                raise ValueError(
                    f"Line {line_no}: conversation must include at least one 'user' "
                    "and one 'assistant' message."
                )

            num_examples += 1
            total_messages += len(messages)
            if user_turns > 1:
                multi_turn_examples += 1

    if num_examples == 0:
        raise ValueError(f"Dataset file is empty: {resolved}")

    return {
        "dataset_path": str(resolved),
        "num_examples": num_examples,
        "total_messages": total_messages,
        "multi_turn_examples": multi_turn_examples,
        "avg_messages_per_example": round(total_messages / num_examples, 2),
        "roles_seen": sorted(roles_seen),
    }


def _import_training_deps(use_qlora: bool) -> dict[str, Any]:
    """Import optional heavy ML dependencies with a clear installation hint."""
    missing: list[str] = []
    deps: dict[str, Any] = {}

    for mod_name in ("torch", "datasets", "transformers", "peft", "trl"):
        try:
            deps[mod_name] = __import__(mod_name)
        except ImportError:
            missing.append(mod_name)

    if use_qlora:
        try:
            deps["bitsandbytes"] = __import__("bitsandbytes")
        except ImportError:
            missing.append("bitsandbytes")

    if missing:
        raise ImportError(f"Missing packages: {', '.join(missing)}.\n{INSTALL_HINT}")

    return deps


def build_training_config(args: argparse.Namespace) -> dict[str, Any]:
    """Build a serializable training configuration dictionary from CLI args."""
    return {
        "base_model": args.base_model,
        "dataset": str(resolve_dataset_path(args.dataset)),
        "output_dir": str(Path(args.output_dir)),
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "use_qlora": args.use_qlora,
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    }


def run_finetune(args: argparse.Namespace) -> dict[str, Any]:
    """Validate dataset and run LoRA/QLoRA fine-tuning (or dry-run summary)."""
    dataset_stats = validate_dataset(args.dataset)
    config = build_training_config(args)

    if args.dry_run:
        return {
            "status": "dry_run_ok",
            "dataset_stats": dataset_stats,
            "training_config": config,
        }

    deps = _import_training_deps(use_qlora=args.use_qlora)
    torch = deps["torch"]
    datasets_mod = deps["datasets"]
    transformers = deps["transformers"]
    peft = deps["peft"]
    trl = deps["trl"]

    settings = Settings.from_env()
    hf_token = settings.hf_token

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.base_model,
        token=hf_token,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = None
    if args.use_qlora:
        compute_dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16
        )
        quantization_config = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model_kwargs: dict[str, Any] = {
        "token": hf_token,
        "device_map": "auto" if torch.cuda.is_available() else None,
    }
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config
    elif torch.cuda.is_available():
        model_kwargs["torch_dtype"] = torch.bfloat16

    model = transformers.AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)
    if args.use_qlora:
        model = peft.prepare_model_for_kbit_training(model)

    lora_config = peft.LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=config["target_modules"],
    )

    raw_dataset = datasets_mod.load_dataset(
        "json",
        data_files=dataset_stats["dataset_path"],
        split="train",
    )

    def _format_example(example: dict[str, Any]) -> dict[str, str]:
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            text = tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
        else:
            text = "\n".join(
                f"<|{m['role']}|>\n{m['content']}" for m in example["messages"]
            )
        return {"text": text}

    formatted_dataset = raw_dataset.map(_format_example)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = transformers.TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        logging_steps=5,
        save_strategy="epoch",
        bf16=bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        fp16=bool(torch.cuda.is_available() and not torch.cuda.is_bf16_supported()),
        report_to="none",
    )

    trainer = trl.SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=formatted_dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    return {
        "status": "completed",
        "output_dir": str(output_dir.resolve()),
        "dataset_stats": dataset_stats,
        "training_config": config,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optional LoRA / QLoRA fine-tuning script for UniDesk Assistant."
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="meta-llama/Llama-3.2-3B-Instruct",
        help="Hugging Face base model ID to adapt with LoRA.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/finetune_dataset.jsonl",
        help="Path to chat-format JSONL training dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="lora_adapters",
        help="Directory to save trained LoRA adapter weights (gitignored).",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate.")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank (r).")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha scaling factor.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout rate.")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-device train batch size.")
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=1024,
        help="Maximum sequence length for SFT formatting.",
    )
    parser.add_argument(
        "--use-qlora",
        action="store_true",
        help="Enable 4-bit NF4 QLoRA quantization via bitsandbytes.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset format and print training config without requiring GPU/PEFT.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run_finetune(args)
    except ImportError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as exc:
        print(f"[DATASET ERROR] {exc}", file=sys.stderr)
        return 2

    if result["status"] == "dry_run_ok":
        print("LoRA Fine-Tuning Dry-Run Validation Passed")
        print("-" * 50)
        print("Dataset Summary:")
        print(json.dumps(result["dataset_stats"], indent=2))
        print("\nTraining Configuration:")
        print(json.dumps(result["training_config"], indent=2))
    else:
        print(f"LoRA fine-tuning completed. Adapters saved to: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
