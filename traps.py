"""The five traps, demonstrated on your own model and your own request.

This is the file to run live. Each trap prints what goes wrong, so you can see
the failure rather than take it on trust. It reads the same JSON request and
MODEL_ID (from .env) as decide.py, and builds the same prompt.

Run:
    uv run traps.py                                          # built-in example
    uv run traps.py data/route_tickets_examples.json
    uv run traps.py data/route_tickets_examples.json --trap 2   # just one
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer

from decide import build_decide_prompt
from schemas import DecideRequest, Label, load_request

# Trap 5: route only when the top label is this sure and this far ahead.
MIN_CONFIDENCE = 0.60
MIN_MARGIN = 0.15


def rule(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def first_ids(tok, labels: list[Label], prefix: str = "") -> list[int]:
    """The first token of each label code: what decide.py scores."""
    return [tok.encode(prefix + label.code, add_special_tokens=False)[0] for label in labels]


def score(model, tok, prompt: str, label_ids: list[int]) -> tuple[list[float], float]:
    """Probabilities across our labels, plus how much of the WHOLE distribution they hold."""
    inputs = tok(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        full = torch.softmax(model(**inputs).logits[0, -1], dim=-1)
    picked = full[label_ids]
    return (picked / picked.sum()).tolist(), float(picked.sum())


def show(labels: list[Label], probs: list[float]) -> str:
    return "  ".join(f"{label.name}={p:.2f}" for label, p in zip(labels, probs))


def top(labels: list[Label], probs: list[float]) -> tuple[Label, float]:
    return max(zip(labels, probs), key=lambda kv: kv[1])


def trap_1_whitespace(model, tok, request: DecideRequest) -> None:
    rule("TRAP 1: 'A' and ' A' are different tokens")
    for label in request.labels:
        for text in [label.code, " " + label.code]:
            print(f"  {text!r:12s} -> {tok.encode(text, add_special_tokens=False)}")

    prompt = build_decide_prompt(tok, request)[0]
    print(f"\n  query: {request.queries[0]}")
    print(f"  The prompt ends with {prompt[-22:]!r}")
    print("  Same prompt, same model, two different tokens read:\n")
    for name, prefix in [("reading 'A' ", ""), ("reading ' A'", " ")]:
        probs, mass = score(model, tok, prompt, first_ids(tok, request.labels, prefix))
        print(f"  {name}  label mass {mass:6.1%}   {show(request.labels, probs)}")
    print("\n  Both rows sum to one and both look like an answer. Only one of them")
    print("  reads a token the model would actually write next. The label mass")
    print("  tells you which: measure it, never guess.")


def trap_2_split(tok, request: DecideRequest) -> None:
    rule("TRAP 2: a label can silently split into several tokens")
    print("  code (what decide.py scores):")
    for label in request.labels:
        ids = tok.encode(label.code, add_special_tokens=False)
        flag = "ok" if len(ids) == 1 else "SPLITS -> cannot be scored"
        print(f"    {label.code!r:22s} -> {str(ids):18s} {flag}")
    print("  name (if you scored the name instead):")
    for label in request.labels:
        ids = tok.encode(label.name, add_special_tokens=False)
        flag = "ok" if len(ids) == 1 else "SPLITS -> cannot be scored"
        print(f"    {label.name!r:22s} -> {str(ids):18s} {flag}")
    print("\n  Any label that is not one token cannot sit at the answer position.")
    print("  Scoring ids[0] of a two-token label reads half a word: you get a")
    print("  confident number that means nothing. The fix: assert len == 1.")


def trap_3_not_in_prompt(model, tok, request: DecideRequest) -> None:
    rule("TRAP 3: score a label the model was never shown and the logit is noise")
    print(f"  query: {request.queries[0]}\n")
    ids = first_ids(tok, request.labels)
    for name, shown in [("labels NOT in prompt", False), ("labels in prompt    ", True)]:
        prompt = build_decide_prompt(tok, request, show_labels=shown)[0]
        probs, _ = score(model, tok, prompt, ids)
        print(f"  {name}  {show(request.labels, probs)}")
    print("\n  Both runs return numbers that sum to one. Only the second")
    print("  means anything, because only there were the labels on screen.")


def trap_4_no_escape(model, tok, request: DecideRequest) -> None:
    rule("TRAP 4: without an escape hatch, everything lands somewhere wrong")
    if len(request.labels) < 2:
        print("  skipped: needs at least two labels")
        return
    escape = request.labels[-1]
    print(f"  Treats the last label, {escape.name!r}, as the escape hatch and drops it.\n")
    without = request.model_copy(update={"labels": request.labels[:-1]})
    for query, full_prompt, cut_prompt in zip(
        request.queries, build_decide_prompt(tok, request), build_decide_prompt(tok, without)
    ):
        print(f"  query: {query}")
        for name, labels, prompt in [
            (f"with {escape.name:9s}", request.labels, full_prompt),
            (f"no {escape.name:11s}", without.labels, cut_prompt),
        ]:
            probs, _ = score(model, tok, prompt, first_ids(tok, labels))
            label, p = top(labels, probs)
            print(f"    {name}  -> {label.name} ({p:.2f})   {show(labels, probs)}")
    print("\n  Without the escape label, anything that belongs there is routed to")
    print("  another label and the distribution still sums to one, so it looks")
    print("  decisive. Keep an escape label so wrong answers have somewhere to go.")


def trap_5_near_tie(model, tok, request: DecideRequest) -> None:
    rule("TRAP 5: a near-tie is not a decision")
    ids = first_ids(tok, request.labels)
    for query, prompt in zip(request.queries, build_decide_prompt(tok, request)):
        probs, _ = score(model, tok, prompt, ids)
        ranked = sorted(probs, reverse=True)
        conf = ranked[0]
        margin = conf - (ranked[1] if len(ranked) > 1 else 0.0)
        label, _ = top(request.labels, probs)
        action = "route" if conf >= MIN_CONFIDENCE and margin >= MIN_MARGIN else "review"
        print(f"  top={label.name:10s} conf={conf:.2f} margin={margin:.2f} -> {action:6s}  {query}")
    print(f"\n  Routes only when conf >= {MIN_CONFIDENCE} and margin >= {MIN_MARGIN}.")
    print("  Every row has a winner. Only the confident, well-separated ones are")
    print("  safe to automate. The threshold belongs in application code, where")
    print("  you can test it, not in the prompt.")


def main() -> None:
    load_dotenv(".env")
    MODEL_ID = os.environ.get(
        "MODEL_ID",
        "Qwen/Qwen2.5-1.5B-Instruct",
    )

    parser = argparse.ArgumentParser(
        f"Typesafe Jev Traps, using {MODEL_ID}, "
        "demonstrates five ways label scoring silently goes wrong on a JSON request."
    )
    parser.add_argument(
        "file",
        type=Path,
        nargs="?",
        default=None,
        help="Path to the JSON request file (default: built-in example).",
    )
    parser.add_argument(
        "--trap",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=None,
        help="Run only this trap (default: all five).",
    )
    args = parser.parse_args()

    request = load_request(args.file)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = None
    if args.trap != 2:  # trap 2 only needs the tokenizer
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID).float().eval()  # float32

    if args.trap in (None, 1):
        trap_1_whitespace(model, tok, request)
    if args.trap in (None, 2):
        trap_2_split(tok, request)
    if args.trap in (None, 3):
        trap_3_not_in_prompt(model, tok, request)
    if args.trap in (None, 4):
        trap_4_no_escape(model, tok, request)
    if args.trap in (None, 5):
        trap_5_near_tie(model, tok, request)


if __name__ == "__main__":
    main()
