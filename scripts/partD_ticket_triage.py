
import json
import re
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "tickets.csv"
ZERO_SHOT_PATH = PROJECT_ROOT / "prompts" / "triage_zero_shot.txt"
FEW_SHOT_PATH = PROJECT_ROOT / "prompts" / "triage_few_shot.txt"

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

RESULTS_PATH = REPORT_DIR / "partD_triage_results.csv"
REPORT_PATH = REPORT_DIR / "partD_support_assistant.md"

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
RANDOM_STATE = 42
EVALUATION_SIZE = 100

LABELS = [
    "account",
    "delivery_delay",
    "food_quality",
    "payment_failure",
    "refund",
    "wrong_item",
]

# --------------------------------------------------
# 2. LOAD DATA AND PROMPTS
# --------------------------------------------------

print("\nLOADING TICKET DATA")

tickets = pd.read_csv(DATA_PATH)

assert len(tickets) == 600, f"Expected 600 tickets, got {len(tickets)}"
assert {"ticket_id", "text", "category"}.issubset(tickets.columns)

assert set(tickets["category"].unique()) == set(LABELS)

evaluation = tickets.sample(
    n=EVALUATION_SIZE,
    random_state=RANDOM_STATE,
).copy()

zero_shot_prompt = ZERO_SHOT_PATH.read_text(encoding="utf-8")
few_shot_prompt = FEW_SHOT_PATH.read_text(encoding="utf-8")

print("Total tickets:", len(tickets))
print("Evaluation tickets:", len(evaluation))
print("Categories:", sorted(tickets["category"].unique()))

# --------------------------------------------------
# 3. FEW-SHOT TEXT-DISJOINTNESS CHECK
# --------------------------------------------------

example_matches = re.findall(
    r'Ticket:\s*"([^"]+)"',
    few_shot_prompt,
)

evaluation_texts = set(evaluation["text"].astype(str))

overlapping_examples = [
    example
    for example in example_matches
    if example in evaluation_texts
]

assert len(example_matches) == 6, (
    f"Expected six few-shot examples, found {len(example_matches)}"
)

assert len(overlapping_examples) == 0, (
    "Few-shot examples overlap with evaluation ticket text. "
    f"Replace these examples: {overlapping_examples}"
)

print("\nFEW-SHOT DATA LEAKAGE CHECK")
print("Example count:", len(example_matches))
print("Evaluation text overlap:", len(overlapping_examples))
print("PASS: Few-shot examples are text-disjoint from evaluation data")

# --------------------------------------------------
# 4. LOAD LOCAL LANGUAGE MODEL
# --------------------------------------------------

print("\nLOADING LOCAL MODEL")
print("Model:", MODEL_NAME)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,
)

model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

print("Device:", device)
print("Model loaded successfully")

# --------------------------------------------------
# 5. CLASSIFY ONE TICKET
# --------------------------------------------------

invalid_output_count = 0


def classify_ticket(text, prompt):
    """
    Classify a ticket using the supplied prompt.

    Returns:
        One valid category string, or None if output is invalid.
    """

    global invalid_output_count

    full_prompt = prompt.replace("{ticket_text}", str(text))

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

    # Decode only the newly generated answer
    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]

    answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

    # Extract a JSON object from the model response
    match = re.search(r"\{.*?\}", answer, flags=re.DOTALL)

    if match is None:
        invalid_output_count += 1
        return None

    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        invalid_output_count += 1
        return None

    # Validate exact JSON structure
    if not isinstance(parsed, dict):
        invalid_output_count += 1
        return None

    if set(parsed.keys()) != {"category"}:
        invalid_output_count += 1
        return None

    category = parsed["category"]

    if category not in LABELS:
        invalid_output_count += 1
        return None

    return category



# --------------------------------------------------
# 6. RUN EVALUATION WITH BOTH PROMPTS
# --------------------------------------------------

results = []
evaluation_summary = {}

prompt_versions = {
    "zero_shot": zero_shot_prompt,
    "few_shot": few_shot_prompt,
}

for prompt_name, prompt_text in prompt_versions.items():

    print(f"\nEVALUATING PROMPT: {prompt_name}")

    predictions = []
    errors_before = invalid_output_count

    for index, row in evaluation.iterrows():

        prediction = classify_ticket(
            text=row["text"],
            prompt=prompt_text,
        )

        predictions.append(prediction)

        if len(predictions) % 10 == 0:
            print(
                f"Processed {len(predictions)}/{EVALUATION_SIZE} tickets"
            )

    errors = invalid_output_count - errors_before

    valid_indices = [
        i for i, prediction in enumerate(predictions)
        if prediction is not None
    ]

    y_true_valid = [
        evaluation.iloc[i]["category"]
        for i in valid_indices
    ]

    y_pred_valid = [
        predictions[i]
        for i in valid_indices
    ]

    # Accuracy among valid model outputs
    accuracy = (
        accuracy_score(y_true_valid, y_pred_valid)
        if valid_indices
        else 0.0
    )

    # Correct predictions divided by all evaluation tickets.
    # Invalid outputs are treated as incorrect.
    total_correct = sum(
        predictions[i] == evaluation.iloc[i]["category"]
        for i in valid_indices
    )

    overall_accuracy = total_correct / EVALUATION_SIZE
    invalid_rate = errors / EVALUATION_SIZE

    report_dict = classification_report(
        y_true_valid,
        y_pred_valid,
        labels=LABELS,
        zero_division=0,
        output_dict=True,
    )

    matrix = confusion_matrix(
        y_true_valid,
        y_pred_valid,
        labels=LABELS,
    )

    print("\nAccuracy:", round(accuracy, 4))
    print("Invalid outputs:", errors)
    print("Invalid rate:", round(invalid_rate, 4))

    print("\nPER-CLASS PRECISION / RECALL / F1")

    print(
        classification_report(
            y_true_valid,
            y_pred_valid,
            labels=LABELS,
            zero_division=0,
        )
    )

    print("\nCONFUSION MATRIX")
    print(matrix)

    # Store metrics for automatic report generation
    evaluation_summary[prompt_name] = {
        "accuracy": accuracy,
        "overall_accuracy": overall_accuracy,
        "invalid_outputs": errors,
        "invalid_rate": invalid_rate,
        "classification_report": report_dict,
        "confusion_matrix": matrix,
        "correct": total_correct,
    }

    # Save each ticket prediction
    for i, row in evaluation.iterrows():

        results.append(
            {
                "prompt": prompt_name,
                "ticket_id": row["ticket_id"],
                "true_category": row["category"],
                "predicted_category": predictions[
                    evaluation.index.get_loc(i)
                ],
            }
        )


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_PATH,
    index=False,
)

print("\nRESULTS SAVED")
print(RESULTS_PATH)


# --------------------------------------------------
# 8. GENERATE FULL PART D REPORT AUTOMATICALLY
# --------------------------------------------------

zero = evaluation_summary["zero_shot"]
few = evaluation_summary["few_shot"]

report_lines = [
    "# Part D — Support Assistant",
    "",
    "## Task 1 — Prompt-engineered Ticket Triage",
    "",
    "### Objective",
    "",
    "Classify customer support tickets into six predefined categories",
    "using a local instruction-following language model.",
    "Compare zero-shot and few-shot prompting without additional model training.",
    "",
    "### Dataset and Experimental Setup",
    "",
    f"- Dataset: `data/tickets.csv`",
    f"- Total tickets: {len(tickets)}",
    f"- Evaluation sample: {EVALUATION_SIZE}",
    f"- Sampling seed: {RANDOM_STATE}",
    f"- Model: `{MODEL_NAME}`",
    f"- Device: {device}",
    "- Decoding: deterministic greedy decoding (`do_sample=False`)",
    "- Output format: JSON containing exactly one `category` key",
    f"- Categories: {', '.join(LABELS)}",
    "- Few-shot examples checked for exact text overlap with evaluation tickets.",
    "- Both prompt strategies use the same evaluation sample.",
    "",
    "### Overall Results",
    "",
    "| Metric | Zero-shot | Few-shot |",
    "|---|---:|---:|",
    f"| Valid-output accuracy | {zero['accuracy']:.2%} | {few['accuracy']:.2%} |",
    f"| Overall accuracy (invalid counted incorrect) | {zero['overall_accuracy']:.2%} | {few['overall_accuracy']:.2%} |",
    f"| Invalid outputs | {zero['invalid_outputs']} | {few['invalid_outputs']} |",
    f"| Invalid output rate | {zero['invalid_rate']:.2%} | {few['invalid_rate']:.2%} |",
    "",
    f"Few-shot accuracy improvement: {(few['accuracy'] - zero['accuracy']) * 100:.2f} percentage points.",
    "",
    "### Per-class Metrics",
    "",
]

# Automatically build per-class metric tables
for prompt_name, summary in evaluation_summary.items():

    report_dict = summary["classification_report"]

    report_lines.extend([
        f"#### {prompt_name.replace('_', ' ').title()}",
        "",
        "| Category | Precision | Recall | F1-score | Support |",
        "|---|---:|---:|---:|---:|",
    ])

    for label in LABELS:

        metric = report_dict[label]

        report_lines.append(
            f"| {label} | "
            f"{metric['precision']:.2f} | "
            f"{metric['recall']:.2f} | "
            f"{metric['f1-score']:.2f} | "
            f"{int(metric['support'])} |"
        )

    for average_name in ["macro avg", "weighted avg"]:

        metric = report_dict[average_name]

        report_lines.append(
            f"| {average_name} | "
            f"{metric['precision']:.2f} | "
            f"{metric['recall']:.2f} | "
            f"{metric['f1-score']:.2f} | "
            f"{int(metric['support'])} |"
        )

    report_lines.append("")


# Automatically generate confusion matrix tables
report_lines.extend([
    "### Confusion Matrices",
    "",
    "Rows represent actual categories; columns represent predicted categories.",
    "",
])

for prompt_name, summary in evaluation_summary.items():

    matrix = summary["confusion_matrix"]

    report_lines.extend([
        f"#### {prompt_name.replace('_', ' ').title()}",
        "",
        "| Actual / Predicted | " + " | ".join(LABELS) + " |",
        "|---|" + "---:|" * len(LABELS),
    ])

    for i, label in enumerate(LABELS):

        values = " | ".join(
            str(int(value))
            for value in matrix[i]
        )

        report_lines.append(
            f"| {label} | {values} |"
        )

    report_lines.append("")


# Automatic error analysis from confusion matrices
report_lines.extend([
    "### Error Analysis",
    "",
])

for prompt_name, summary in evaluation_summary.items():

    matrix = summary["confusion_matrix"]

    misclassifications = []

    for i, actual_label in enumerate(LABELS):
        for j, predicted_label in enumerate(LABELS):

            if i != j and matrix[i, j] > 0:

                misclassifications.append(
                    (
                        int(matrix[i, j]),
                        actual_label,
                        predicted_label,
                    )
                )

    misclassifications.sort(reverse=True)

    report_lines.append(
        f"#### {prompt_name.replace('_', ' ').title()}"
    )
    report_lines.append("")

    if misclassifications:

        report_lines.append(
            "Most frequent category confusions:"
        )
        report_lines.append("")

        for count, actual, predicted in misclassifications[:5]:

            report_lines.append(
                f"- {count} `{actual}` tickets predicted as `{predicted}`."
            )

    else:

        report_lines.append(
            "No category confusions were observed among valid predictions."
        )

    report_lines.append("")


# Comparison and conclusion
improvement = (
    few["accuracy"] - zero["accuracy"]
) * 100

report_lines.extend([
    "### Comparison and Conclusion",
    "",
    f"Zero-shot accuracy was {zero['accuracy']:.2%}, while few-shot accuracy was {few['accuracy']:.2%}.",
    f"Few-shot prompting improved accuracy by {improvement:.2f} percentage points.",
    "",
    f"Zero-shot produced {zero['invalid_outputs']} invalid outputs, compared with {few['invalid_outputs']} for few-shot.",
    "",
    "Few-shot prompting supplies representative examples to guide the model",
    "in distinguishing the six support-ticket categories.",
    "The preferred prompt strategy is selected based on evaluation accuracy",
    "and output validity.",
    "",
    "This evaluation uses a 100-ticket sample from a synthetic dataset.",
    "Performance should be validated on additional unseen and real-world",
    "support tickets before deployment.",
    "",
    "### Artifacts",
    "",
    "- `prompts/triage_zero_shot.txt`",
    "- `prompts/triage_few_shot.txt`",
    "- `scripts/partD_ticket_triage.py`",
    f"- `{RESULTS_PATH.relative_to(PROJECT_ROOT)}`",
    f"- `{REPORT_PATH.relative_to(PROJECT_ROOT)}`",
    "",
    "### Status",
    "",
    "Task 1 — Prompt-engineered Ticket Triage: Completed.",
    "",
])

REPORT_PATH.write_text(
    "\n".join(report_lines),
    encoding="utf-8",
)

print("\nFULL REPORT GENERATED")
print(REPORT_PATH)

print("\nTASK D1 TRIAGE SCRIPT FINISHED")

