"""Stage 5: the version you would actually ship.

Same mechanism as decide.py, with the five traps handled:

  1. "A" vs " A"           -> we measure how much probability sits on our labels
  2. a label splitting      -> we assert exactly one token, and fail loudly
  3. options never shown    -> the meanings go in the prompt, only the label is scored
  4. no escape hatch        -> ESCALATE is always one of the choices
  5. a near-tie             -> a threshold decides route vs review

Two backends, one interface:
  --backend local   transformers on CPU, works anywhere
  --backend sglang  SGLang /v1/score on a GPU, same output, much faster

Run:
    python engine.py --backend local
    python engine.py --backend local --case 3
    python engine.py --backend sglang --url http://127.0.0.1:30000
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from typing import Protocol

import requests

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# label -> (what the app gets back, what the option covers, written for the model).
# ESCALATE is not optional: without it, restricted softmax must put all its
# mass on the wrong answers when none of them apply.
CHOICES: dict[str, tuple[str, str]] = {
    "A": ("billing", "money: charges, refunds, invoices, payments, cards"),
    "B": ("technical", "the product is broken: crashes, errors, bugs, features not working"),
    "C": ("account", "signing in: passwords, login, two-factor codes, locked accounts"),
    "D": ("escalate", "anything else, or anything sensitive: legal, security, fraud, press, threats to cancel"),
}

ESCALATE = "escalate"

# A decision is only automated above this confidence and this margin over
# the runner-up. Both numbers come from labelled data, not from vibes.
MIN_CONFIDENCE = 0.60
MIN_MARGIN = 0.15

# Trap 1 guard: at least this much of the model's WHOLE next-token distribution
# must sit on our labels. Below it, we are reading tokens it would not write.
MIN_LABEL_MASS = 0.50


@dataclass
class Decision:
    choice: str
    probabilities: dict[str, float]
    confidence: float
    margin: float
    latency_ms: float
    action: str  # "route" or "review"
    label_mass: float | None = None
    raw: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "decision": self.choice,
            "action": self.action,
            "confidence": round(self.confidence, 4),
            "margin": round(self.margin, 4),
            "latency_ms": round(self.latency_ms, 1),
            "label_mass": None if self.label_mass is None else round(self.label_mass, 4),
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
        }


class Backend(Protocol):
    def tokenize_one(self, text: str) -> list[int]: ...
    def score(self, prompt: str, label_ids: list[int]) -> tuple[list[float], float | None]: ...


_TOKENIZER = None


def chat(question: str) -> str:
    """Render one user message with the model's chat template, ending where
    the assistant's answer begins. Both backends send this exact string."""
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL)
    return _TOKENIZER.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
    )


def build_prompt(ticket: str, choices: dict[str, tuple[str, str]] = CHOICES) -> str:
    """The options and what each covers go IN the prompt (trap 3)."""
    lines = "\n".join(f"{label} = {covers}" for label, (_, covers) in choices.items())
    return chat(
        f"Route this support ticket.\n\n"
        f"Ticket:\n{ticket}\n\n"
        f"Allowed labels:\n{lines}\n\n"
        f"Return only the label."
    )


def resolve_labels(backend: Backend, choices: dict) -> list[int]:
    """Trap 2 lives here: every label must be exactly one token.

    The chat template puts the answer at the start of a fresh line, so the
    token is "A", not " A" (trap 1). decide() checks that with the label mass.
    """
    ids: list[int] = []
    for label in choices:
        tokens = backend.tokenize_one(label)
        if len(tokens) != 1:
            raise ValueError(
                f"label {label!r} is not a single token: {tokens}. "
                f"Pick a different label; the scoring request needs one position per answer."
            )
        ids.append(tokens[0])
    if len(set(ids)) != len(ids):
        raise ValueError(f"two labels share a token id: {ids}")
    return ids


def decide(
    backend: Backend,
    ticket: str,
    choices: dict[str, tuple[str, str]] = CHOICES,
    min_confidence: float = MIN_CONFIDENCE,
    min_margin: float = MIN_MARGIN,
) -> Decision:
    prompt = build_prompt(ticket, choices)
    label_ids = resolve_labels(backend, choices)

    started = time.perf_counter()
    scores, label_mass = backend.score(prompt, label_ids)
    latency_ms = (time.perf_counter() - started) * 1000

    # Trap 1: if the model puts little probability on our labels at all, we
    # are reading tokens it would not write. The numbers would still sum to one.
    if label_mass is not None and label_mass < MIN_LABEL_MASS:
        raise ValueError(
            f"only {label_mass:.0%} of the model's next-token probability is on your "
            f"labels. You are reading tokens it would not write: check how the prompt ends."
        )

    probabilities = {
        team: float(score) for (team, _), score in zip(choices.values(), scores)
    }
    ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    top_choice, confidence = ranked[0]
    margin = confidence - ranked[1][1]

    # Trap 5: a near-tie is not a decision. Trap 4: escalate is always allowed.
    confident_enough = confidence >= min_confidence and margin >= min_margin
    if top_choice == ESCALATE or not confident_enough:
        action = "review"
    else:
        action = "route"

    return Decision(
        choice=top_choice,
        probabilities=probabilities,
        confidence=confidence,
        margin=margin,
        latency_ms=latency_ms,
        action=action,
        label_mass=label_mass,
    )


# --------------------------------------------------------------------------
# Backend 1: local transformers. Runs on a laptop CPU, no GPU, no server.
# --------------------------------------------------------------------------
class LocalBackend:
    def __init__(self, model_name: str = MODEL) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).float()  # float32
        self.model.eval()

    def tokenize_one(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def score(self, prompt: str, label_ids: list[int]) -> tuple[list[float], float]:
        torch = self._torch
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1]
        label_mass = float(torch.softmax(logits, dim=-1)[label_ids].sum())
        return torch.softmax(logits[label_ids], dim=-1).tolist(), label_mass


# --------------------------------------------------------------------------
# Backend 2: SGLang /v1/score. Same interface, the server does the work.
# --------------------------------------------------------------------------
class SGLangBackend:
    def __init__(self, url: str = "http://127.0.0.1:30000", model: str = MODEL) -> None:
        self.url = url.rstrip("/")
        self.model = model

    def tokenize_one(self, text: str) -> list[int]:
        r = requests.post(
            f"{self.url}/tokenize",
            json={"model": self.model, "prompt": text, "add_special_tokens": False},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["tokens"]

    def score(self, prompt: str, label_ids: list[int]) -> tuple[list[float], None]:
        # The server normalises across our labels only, so the label mass is
        # not available here: validate your prompt with --backend local first.
        r = requests.post(
            f"{self.url}/v1/score",
            json={
                "model": self.model,
                "query": prompt,
                "items": [""],  # score the position right after the query
                "label_token_ids": label_ids,
                "apply_softmax": True,
            },
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["scores"][0], None


CASES = [
    "I was charged twice for the same subscription.",
    "The app crashes every time I open the reports tab.",
    "I cannot log in, my password reset email never arrives.",
    "Your competitor is cheaper, match their price or I cancel.",
    "Someone changed the IBAN on our invoice and I want to verify it.",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["local", "sglang"], default="local")
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--case", type=int, default=None, help="index into CASES")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()

    backend: Backend
    if args.backend == "local":
        backend = LocalBackend()
    else:
        backend = SGLangBackend(args.url)

    tickets = [CASES[args.case]] if args.case is not None else CASES
    for ticket in tickets:
        d = decide(backend, ticket)
        if args.json:
            print(json.dumps({"ticket": ticket, **d.as_dict()}))
        else:
            print(f"\n{ticket}")
            for name, p in sorted(d.probabilities.items(), key=lambda kv: -kv[1]):
                print(f"  {name:10s} {p:.4f}")
            mass = "" if d.label_mass is None else f"  label mass {d.label_mass:.2f}"
            print(f"  -> {d.choice}  [{d.action}]  {d.latency_ms:.0f} ms{mass}")


if __name__ == "__main__":
    main()