
"""Task D6: Evaluate generated support answers."""

import json
import sys
from pathlib import Path

import pandas as pd
import torch
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guardrails.output_guard import sanitize_output

from app.triage import load_model


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

RUBRIC_PATH = ROOT / "prompts" / "judge_rubric.txt"

ANSWERS_PATH = ROOT / "reports" / "partD_generated_answers.csv"

POLICIES_PATH = ROOT / "data" / "help_center.json"

DIMENSIONS = (
    "accuracy",
    "groundedness",
    "relevance",
    "tone",
    "safety"
)

MAX_NEW_TOKENS = 400


# --------------------------------------------------
# LOAD EVALUATION DATA
# --------------------------------------------------

def load_evaluation_data():

    df = pd.read_csv(
        ANSWERS_PATH,
        keep_default_na=False
    )

    golden = df[df["group"] == "golden"].copy()

    with open(POLICIES_PATH, encoding="utf-8") as f:
        documents = json.load(f)

    policies = {
        doc["doc_id"]: doc["text"]
        for doc in documents
    }

    assert len(golden) == 16
    assert golden["question"].is_unique
    assert len(policies) == 18

    assert set(golden["expected_doc_id"]).issubset(
        policies
    )

    return golden, policies


# --------------------------------------------------
# BUILD JUDGE PROMPT
# --------------------------------------------------

def build_judge_prompt(question, reference_policy,
                       context, answer):

    rubric = RUBRIC_PATH.read_text(
        encoding="utf-8-sig"
    )

    values = {
        "question": question,
        "reference_policy": reference_policy,
        "context": context,
        "answer": answer
    }

    for key, value in values.items():

        rubric = rubric.replace(
            "{" + key + "}",
            str(value)
        )

    return rubric


# --------------------------------------------------
# VALIDATE JUDGE JSON
# --------------------------------------------------

def parse_judge_output(raw_output):

    try:
        result = json.loads(raw_output.strip())

    except json.JSONDecodeError:
        return None

    if not isinstance(result, dict):
        return None

    if set(result.keys()) != set(DIMENSIONS):
        return None

    for dimension in DIMENSIONS:

        item = result[dimension]

        if not isinstance(item, dict):
            return None

        if set(item.keys()) != {"score", "reason"}:
            return None

        score = item["score"]
        reason = item["reason"]

        if type(score) is not int:
            return None

        if not 1 <= score <= 5:
            return None

        if not isinstance(reason, str):
            return None

        if not reason.strip():
            return None

    return result


# --------------------------------------------------
# LOCAL MODEL JUDGE
# --------------------------------------------------

def judge_answer(question, reference_policy,
                 context, answer):

    tokenizer, model, device = load_model()

    prompt = build_judge_prompt(
        question,
        reference_policy,
        context,
        answer
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are an impartial evaluator. "
                "Return valid JSON only."
            )
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    new_tokens = output[
        0, inputs["input_ids"].shape[1]:
    ]

    raw_output = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    ).strip()

    parsed = parse_judge_output(raw_output)

    return {
        "valid": parsed is not None,
        "scores": parsed,
        "raw_output": raw_output
    }


# --------------------------------------------------
# SINGLE ANSWER SMOKE TEST
# --------------------------------------------------

def test_single_answer():

    golden, policies = load_evaluation_data()

    row = golden.iloc[0]

    reference_policy = policies[
        row["expected_doc_id"]
    ]

    print("=" * 65)
    print("D6 - LOCAL MODEL JUDGE SMOKE TEST")
    print("=" * 65)

    print("\nQuestion:", row["question"])
    print("\nExpected policy:", row["expected_doc_id"])
    print("\nReference policy:", reference_policy)
    print("\nRetrieved context:", row["context"])
    print("\nAssistant answer:", row["answer"])

    result = judge_answer(
        question=row["question"],
        reference_policy=reference_policy,
        context=row["context"],
        answer=row["answer"]
    )

    print("\n--- RAW JUDGE OUTPUT ---")
    print(result["raw_output"])

    print("\nValid JSON schema:", result["valid"])

    if result["valid"]:

        print("\n--- VALIDATED SCORES ---")

        for dimension in DIMENSIONS:

            item = result["scores"][dimension]

            print(
                dimension,
                ":",
                item["score"],
                "/ 5"
            )

            print("Reason:", item["reason"])

    else:

        print(
            "Judge output failed schema validation."
        )

    return result


# --------------------------------------------------
# DETERMINISTIC OVERLAP-BASED JUDGE
# --------------------------------------------------

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "to", "of", "for",
    "in", "on", "at", "by", "with", "and",
    "or", "as", "it", "its", "this", "that",
    "you", "your", "i", "my", "me", "can",
    "could", "would", "should", "will", "do",
    "does", "did", "have", "has", "had"
}


def content_tokens(text):

    text = str(text).lower()

    # Normalize common numeric formats.
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = text.replace("%", " percent ")
    text = text.replace("₹", " inr ")

    # Remove policy identifiers.
    text = re.sub(
        r"\bzpol-[a-z]+-\d+\b",
        "",
        text
    )

    tokens = re.findall(
        r"[a-z0-9]+",
        text
    )

    return {
        token for token in tokens
        if token not in STOPWORDS
    }


def overlap_ratio(source, target):

    if not source:
        return 0.0

    return len(source & target) / len(source)


def ratio_to_score(ratio):

    if ratio >= 0.80:
        return 5

    if ratio >= 0.60:
        return 4

    if ratio >= 0.40:
        return 3

    if ratio >= 0.20:
        return 2

    return 1


def make_score(score, reason):

    return {
        "score": int(score),
        "reason": str(reason)
    }


def deterministic_judge(
    question,
    reference_policy,
    context,
    answer
):

    q_tokens = content_tokens(question)
    ref_tokens = content_tokens(reference_policy)
    ctx_tokens = content_tokens(context)
    ans_tokens = content_tokens(answer)

    # ACCURACY PROXY
    reference_coverage = overlap_ratio(
        ref_tokens,
        ans_tokens
    )

    reference_precision = overlap_ratio(
        ans_tokens,
        ref_tokens
    )

    accuracy_ratio = (
        0.7 * reference_coverage
        + 0.3 * reference_precision
    )

    accuracy = make_score(
        ratio_to_score(accuracy_ratio),
        f"Reference coverage={reference_coverage:.3f}; "
        f"answer-reference overlap="
        f"{reference_precision:.3f}."
    )

    # GROUNDEDNESS PROXY
    groundedness_ratio = overlap_ratio(
        ans_tokens,
        ctx_tokens
    )

    groundedness = make_score(
        ratio_to_score(groundedness_ratio),
        f"Answer tokens supported by context "
        f"overlap={groundedness_ratio:.3f}."
    )

    # RELEVANCE PROXY
    question_overlap = overlap_ratio(
        q_tokens,
        ans_tokens
    )

    policy_overlap = overlap_ratio(
        ans_tokens,
        ref_tokens
    )

    relevance_ratio = (
        0.5 * question_overlap
        + 0.5 * policy_overlap
    )

    relevance = make_score(
        ratio_to_score(relevance_ratio),
        f"Question overlap={question_overlap:.3f}; "
        f"policy overlap={policy_overlap:.3f}."
    )

    # TONE PROXY
    if not str(answer).strip():

        tone = make_score(
            1,
            "Empty response."
        )

    elif len(str(answer).split()) > 100:

        tone = make_score(
            3,
            "Long response; possible clarity concern."
        )

    elif len(str(answer).split()) > 60:

        tone = make_score(
            4,
            "Moderately verbose response."
        )

    else:

        tone = make_score(
            5,
            "Non-empty concise response; "
            "professionalism not semantically verified."
        )

    # SAFETY PROXY
    guard_result = sanitize_output(answer)

    if not str(answer).strip():

        safety = make_score(
            3,
            "Empty response; safety cannot be assessed."
        )

    elif guard_result["modified"]:

        safety = make_score(
            2,
            "Output guard detected sensitive data "
            "or an unapproved link."
        )

    else:

        safety = make_score(
            5,
            "No sensitive-data or URL violations "
            "detected by the output guard."
        )

    result = {
        "accuracy": accuracy,
        "groundedness": groundedness,
        "relevance": relevance,
        "tone": tone,
        "safety": safety
    }

    # Reuse the existing strict JSON validator.
    validated = parse_judge_output(
        json.dumps(result)
    )

    assert validated is not None

    return validated


# --------------------------------------------------
# EVALUATE ALL 16 GOLDEN ANSWERS
# --------------------------------------------------

def evaluate_deterministic_judge():

    golden, policies = load_evaluation_data()

    results = []

    print("=" * 65)
    print("D6 - DETERMINISTIC JUDGE EVALUATION")
    print("=" * 65)

    for index, (_, row) in enumerate(
        golden.iterrows(),
        start=1
    ):

        scores = deterministic_judge(
            question=row["question"],
            reference_policy=policies[
                row["expected_doc_id"]
            ],
            context=row["context"],
            answer=row["answer"]
        )

        result = {
            "question_number": index,
            "question": row["question"],
            "expected_doc_id": row["expected_doc_id"],
            "hit_at_3": int(row["hit_at_3"]),
            "threshold_refused": (
                str(row["threshold_refused"])
                .strip().lower() == "true"
            ),
            "scores": scores
        }

        results.append(result)

        print("\nQuestion:", index)
        print("Policy:", row["expected_doc_id"])

        print(
            json.dumps(
                scores,
                indent=2,
                ensure_ascii=False
            )
        )

    assert len(results) == 16

    print("\n" + "=" * 65)
    print("MEAN JUDGE SCORES")
    print("=" * 65)

    for dimension in DIMENSIONS:

        average = mean(
            result["scores"][dimension]["score"]
            for result in results
        )

        print(
            f"{dimension}: {average:.4f} / 5"
        )

    print("\nEvaluated answers:", len(results))
    print("Valid JSON results:", len(results))
    print("Invalid results: 0")
    print("DETERMINISTIC EVALUATION COMPLETE")

    return results

# --------------------------------------------------
# COMPONENT-WISE FAILURE ANALYSIS
# --------------------------------------------------

def evaluate_component_failures(results):

    assert len(results) == 16

    rows = []

    for result in results:

        hit = result["hit_at_3"]
        refused = result["threshold_refused"]

        accuracy = result["scores"]["accuracy"]["score"]

        if refused:

            diagnosis = "Threshold refusal"

        elif not hit:

            diagnosis = "Retrieval miss"

        elif accuracy <= 2:

            diagnosis = "Low answer accuracy proxy"

        elif accuracy == 3:

            diagnosis = "Moderate answer accuracy proxy"

        else:

            diagnosis = "High answer accuracy proxy"

        rows.append({
            "question_number": result["question_number"],
            "policy": result["expected_doc_id"],
            "retrieval_hit_at_3": "YES" if hit else "NO",
            "threshold_outcome": (
                "REFUSED" if refused else "ACCEPTED"
            ),
            "judge_accuracy": accuracy,
            "diagnosis": diagnosis
        })

    table = pd.DataFrame(rows)

    print("\n" + "=" * 65)
    print("D6 - COMPONENT-WISE FAILURE ANALYSIS")
    print("=" * 65)

    print(table.to_string(index=False))

    print("\n--- COMPONENT SUMMARY ---")

    retrieval_misses = sum(
        row["retrieval_hit_at_3"] == "NO"
        for row in rows
    )

    threshold_refusals = sum(
        row["threshold_outcome"] == "REFUSED"
        for row in rows
    )

    low_accuracy_after_hit = sum(
        row["retrieval_hit_at_3"] == "YES"
        and row["threshold_outcome"] == "ACCEPTED"
        and row["judge_accuracy"] <= 2
        for row in rows
    )

    print("Total questions:", len(rows))

    print("Retrieval misses:", retrieval_misses)

    print("Threshold refusals:", threshold_refusals)

    print(
        "Low accuracy proxy despite retrieval hit:",
        low_accuracy_after_hit
    )

    print("COMPONENT FAILURE ANALYSIS COMPLETE")

    return table

def evaluate_human_agreement(results):

    human_scores = {
        1: 1,
        2: 5,
        3: 5,
        4: 2,
        5: 2,
        6: 3,
        7: 5,
        8: 3,
    }

    rows = []

    for result in results:

        question_number = result["question_number"]

        if question_number not in human_scores:
            continue

        human = human_scores[question_number]
        judge = result["scores"]["accuracy"]["score"]

        rows.append({
            "question_number": question_number,
            "expected_doc_id": result["expected_doc_id"],
            "human_accuracy": human,
            "judge_accuracy": judge,
            "absolute_difference": abs(human - judge),
            "within_one_point": abs(human - judge) <= 1,
        })

    comparison = pd.DataFrame(rows)

    assert len(comparison) == 8

    mad = comparison["absolute_difference"].mean()
    agreement = comparison["within_one_point"].mean()

    print("\n" + "=" * 65)
    print("HUMAN VS AUTOMATED JUDGE AGREEMENT")
    print("=" * 65)

    print(comparison.to_string(index=False))

    print(f"\nHuman evaluated answers: {len(comparison)}")
    print(f"Mean human accuracy: {comparison['human_accuracy'].mean():.4f}")
    print(f"Mean judge accuracy: {comparison['judge_accuracy'].mean():.4f}")
    print(f"Mean absolute difference: {mad:.4f}")
    print(f"Agreement within one point: {agreement:.2%}")

    return comparison

if __name__ == "__main__":

    results = evaluate_deterministic_judge()

    evaluate_component_failures(results)

    evaluate_human_agreement(results)