"""Explainer: what token ids look like, and how one inference step turns
logits into label probabilities.

Run:
    uv run explain.py
"""

import os

import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer

from decide import build_decide_prompt
from schemas import EXAMPLE_REQUEST


def token_ids(model_id: str) -> None:
    """Print the text, then each token as a (piece of text, id) tuple."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    print('tokeninzing different strs then decoding their tokens')
    print(f"using tokenizer: {model_id}\n")
    
    codes = [
        "A", "B", " A",
        "Y", "N", "1", "10",
        "billing", "technical",
        "escalate", "technical support",
    ]
    for code in codes:
        ids = tokenizer.encode(code, add_special_tokens=False)
        print(f"{code!r:22s} -> (token, id): {[(tokenizer.decode([i]), i) for i in ids]}")

    print(
        "\nWhat to notice:\n"
        "  - 'A' and ' A' get different ids: a leading space makes a different token.\n"
        "  - Single letters and digits are one token each, but '10' splits into '1' and '0'.\n"
        "  - Common words like 'billing' are often one token.\n"
        "  - Longer or rarer text, like 'escalate' or 'technical support', splits into several.\n"
        "  A label code must be exactly one token to be scored, so use single letters."
    )
    return 


def inference(model_id: str) -> None:
    """Run one forward pass on trap 3's example and print every step from logits to decision.

    The labels are scored but left out of the prompt, so the model never saw them.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).float().eval()
    request = EXAMPLE_REQUEST

    print("\n" + "=" * 72)
    print("One inference step, from prompt to decision")
    print("=" * 72)

    print("\nStep 1: build the prompt like decide.py, but leave the labels out")
    prompt = build_decide_prompt(tokenizer, request, show_labels=False)[0]
    print(f"  query: {request.queries[0]}")
    print(f"  labels: {', '.join(f'{label.code}={label.name}' for label in request.labels)}")
    print("  These labels are scored but NOT shown in the prompt: the model never saw them.")

    print("\nStep 2: tokenize the prompt")
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    print(f"  {inputs['input_ids'].shape[1]} tokens go into the model")

    print("\nStep 3: one forward pass gives a raw score (logit) for every token in the vocabulary")
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1]  # last position = the answer slot
    print(f"  {logits.shape[0]} logits, one per token id. The 5 highest:")
    for logit, i in zip(*logits.topk(5)):
        print(f"    {tokenizer.decode([int(i)])!r:10s} id {int(i):6d}  logit {float(logit):7.2f}")

    print("\nStep 4: softmax turns all logits into probabilities that sum to 1")
    print("  softmax: p = e^logit / sum of e^logit over all tokens")
    full = torch.softmax(logits, dim=-1)
    print(f"  sum over all {full.shape[0]} tokens = {float(full.sum()):.4f}. The 5 most likely:")
    for prob, i in zip(*full.topk(5)):
        print(f"    {tokenizer.decode([int(i)])!r:10s} id {int(i):6d}  p {float(prob):.4f}")

    print("\nStep 5: softmax over only the label logits (what decide.py does), then pick the highest")
    label_ids = [tokenizer.encode(label.code, add_special_tokens=False)[0] for label in request.labels]
    label_probs = torch.softmax(logits[label_ids], dim=-1)
    for label, i, prob in zip(request.labels, label_ids, label_probs.tolist()):
        print(f"    {label.code!r} ({label.name:9s}) id {i:6d}  logit {float(logits[i]):7.2f}  p {prob:.4f}")
    label, prob = max(zip(request.labels, label_probs.tolist()), key=lambda item: item[1])
    print(f"  decision: {label.name} ({label.code}) ({prob:.4f})")
    print("  These always sum to 1, even if the model never wanted to write a label.")

    print("\nStep 6: how much of the WHOLE distribution (step 4) the labels hold")
    for label, i in zip(request.labels, label_ids):
        print(f"    {label.code!r} ({label.name:9s}) p over all tokens {float(full[i]):.4f}")
    mass = float(full[label_ids].sum())
    print(f"  label mass = {mass:.4f}: the share of all probability that landed on our labels.")
    print("  High mass means the model wanted to answer with a label. Low mass means it")
    print("  wanted to write something else, and step 5 just rescaled leftovers.")
    print("  Mass does not say the label is right: a confidently wrong answer has high mass too.")

def main() -> None:
    load_dotenv(".env")
    model_id = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
    
    # token_ids(model_id)
    inference(model_id)


if __name__ == "__main__":
    main()
