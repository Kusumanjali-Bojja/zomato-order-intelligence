
"""Reusable customer-support ticket classification."""

import json
from pathlib import Path
from functools import lru_cache

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

LABELS = [
    "account",
    "delivery_delay",
    "food_quality",
    "payment_failure",
    "refund",
    "wrong_item",
]

FEW_SHOT_PATH = (
    PROJECT_ROOT / "prompts" / "triage_few_shot.txt"
)


@lru_cache(maxsize=1)
def load_model():
    """Load the local model once, only when required."""

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


def parse_category(answer):
    """Validate the complete JSON response."""

    try:
        parsed = json.loads(answer.strip())
    except (json.JSONDecodeError, TypeError, AttributeError):
        return None

    if not isinstance(parsed, dict):
        return None

    if set(parsed.keys()) != {"category"}:
        return None

    category = parsed["category"]

    if not isinstance(category, str):
        return None

    if category not in LABELS:
        return None

    return category


def classify_ticket(text, prompt=None):
    """Return one valid category or None for invalid output."""

    if prompt is None:
        prompt = FEW_SHOT_PATH.read_text(
            encoding="utf-8"
        )

    tokenizer, model, device = load_model()

    full_prompt = prompt.replace(
        "{ticket_text}", str(text)
    )

    messages = [
        {
            "role": "user",
            "content": full_prompt,
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=60,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][
        inputs["input_ids"].shape[1]:
    ]

    answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

    return parse_category(answer)
