
"""
Reusable grounded customer support assistant.

Task D4 — RAG answering and similarity guardrail.
"""

from pathlib import Path

import torch

from app import retrieval as R
from app.triage import load_model


ROOT = Path(__file__).resolve().parents[1]

PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"

SIMILARITY_THRESHOLD = 0.30

BEST_RETRIEVER = "Hybrid_CrossEncoder"

TOP_K = 3

MAX_NEW_TOKENS = 120

REFUSAL_TEXT = (
    "I don't have information about that. "
    "Please contact support."
)


def build_context(doc_ids):

    context_parts = []

    for doc_id in doc_ids:

        policy_text = R.get_policy_text(doc_id)

        # Avoid duplicating the policy ID if the
        # indexed document already contains it.

        if not policy_text.startswith(f"{doc_id}:"):

            policy_text = f"{doc_id}: {policy_text}"

        context_parts.append(policy_text)

    return "\n\n".join(context_parts)


def build_prompt(question, context):

    template = PROMPT_PATH.read_text(
        encoding="utf-8-sig"
    )

    return template.format(
        context=context,
        question=question
    )


def generate_answer(prompt):

    tokenizer, model, device = load_model()

    messages = [
        {
            "role": "system",
            "content": (
            "You are a helpful customer support assistant. "
            "Use only the supplied policy documents."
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

        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    input_length = inputs["input_ids"].shape[1]

    generated_ids = output_ids[0][input_length:]

    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    ).strip()

    return response


def answer_with_details(
    question,
    threshold=SIMILARITY_THRESHOLD
):

    question = str(question).strip()

    if not question:

        raise ValueError("Question cannot be empty.")

    similarity = R.top_dense_similarity(question)

    # Guardrail runs BEFORE retrieval reranking
    # and language model generation.

    if similarity < threshold:

        return {
            "question": question,
            "similarity": similarity,
            "threshold": threshold,
            "threshold_refused": True,
            "retrieved_doc_ids": [],
            "context": None,
            "prompt": None,
            "generation_called": False,
            "answer": REFUSAL_TEXT
        }

    retriever = R.METHODS[BEST_RETRIEVER]

    retrieved_doc_ids = retriever(question)[:TOP_K]

    context = build_context(retrieved_doc_ids)

    prompt = build_prompt(question, context)

    response = generate_answer(prompt)

    return {
        "question": question,
        "similarity": similarity,
        "threshold": threshold,
        "threshold_refused": False,
        "retrieved_doc_ids": retrieved_doc_ids,
        "context": context,
        "prompt": prompt,
        "generation_called": True,
        "answer": response
    }


def answer(question):

    return answer_with_details(question)["answer"]
