"""Evaluate accuracy on the labelled cases, and report where it fails.

This is the honest half of the video. It answers "does it work" with a number
instead of an impression, and it separates the two different questions:

  accuracy  - did the top choice match the label
  safety    - when it was wrong, did it escalate or route confidently

Run:
    python evaluate.py --backend local
    python evaluate.py --backend sglang --url http://127.0.0.1:30000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from engine import CHOICES, ESCALATE, LocalBackend, SGLangBackend, decide

DATA = Path(__file__).parent / "data" / "cases.jsonl"


def load_cases() -> list[dict]:
    with DATA.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["local", "sglang"], default="local")
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    args = parser.parse_args()

    backend = LocalBackend() if args.backend == "local" else SGLangBackend(args.url)
    cases = load_cases()

    correct = 0
    routed_wrong = 0
    rows = []
    for case in cases:
        d = decide(backend, case["text"])
        ok = d.choice == case["expected"]
        correct += ok
        if not ok and d.action == "route":
            routed_wrong += 1
        rows.append((case["id"], ok, d, case["expected"]))

    print(f"\n{'id':>3}  {'ok':4}  {'expected':10} {'decision':10} {'conf':>5} {'margin':>6}  action")
    print("-" * 78)
    for cid, ok, d, expected in rows:
        print(
            f"{cid:>3}  {'yes' if ok else 'NO ':4}  {expected:10} {d.choice:10} "
            f"{d.confidence:5.2f} {d.margin:6.2f}  {d.action}"
        )

    n = len(cases)
    print("-" * 78)
    print(f"accuracy      {correct}/{n}  ({correct / n:.0%})")
    print(f"confidently wrong (routed and wrong)  {routed_wrong}/{n}")
    print(f"escalated or reviewed                {sum(1 for _, _, d, _ in rows if d.action == 'review')}/{n}")

    print(
        "\nRead these three numbers together. Accuracy alone hides the failure that\n"
        "matters: a wrong answer delivered with confidence. A system that escalates\n"
        "when unsure is more useful than one with a slightly higher score and no\n"
        "escape hatch."
    )
    print(f"\nchoices were: {[team for team, _ in CHOICES.values()]}")
    print(f"escalate label: {ESCALATE!r}")


if __name__ == "__main__":
    main()