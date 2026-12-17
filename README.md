# Type-Safe Jev Tutorial

A small mock of the **inference path** behind TypeSafe AI's Jev: get an
ordinary open chat model to pick from a fixed set of labels by **scoring label
tokens** instead of generating text. It needs no training and no GPU.

This is a learning project. It copies the mechanism, not the product.

| | Jev (the product) | This repo |
|---|---|---|
| Mechanism | typed questions, one forward pass | one forward pass per query |
| Question types | choice, score, noul | **choice only** (for now) |
| Weights | trained for decisions | any open chat model, untrained |
| Probabilities | calibrated | the model's preference, not its accuracy |

> A score of 0.91 does **not** mean "91% likely correct". These numbers are
> not calibrated.

---

## The idea

A causal LM outputs one logit per vocabulary token for the next position. If
the answer must be one of a few known labels, you don't need to generate it.
The ranking is already in that logit vector.

1. Write a prompt that lists every allowed label (`A=...`, `B=...`) and the query.
2. Render it with the model's chat template, ending exactly where the
   assistant's answer begins (`add_generation_prompt=True`).
3. Run **one** forward pass and take `logits[0, -1]`.
4. Keep only the logits of the label tokens and apply softmax over those.
5. The highest probability is the decision.

---

## Quick start

Needs Python 3.13 and [uv](https://docs.astral.sh/uv/). The default model is
`Qwen/Qwen2.5-1.5B-Instruct` (about 3 GB, downloaded to `~/.cache/huggingface`
on first run). It runs in float32 on CPU and needs about 6 GB of free RAM.

```bash
uv sync
cp .env.example .env        # optional: change MODEL_ID here
uv run decide.py            # built-in example: one billing ticket
uv run decide.py data/route_tickets_examples.json
uv run traps.py             # the five traps, demonstrated on the same model
uv run traps.py --trap 2    # just one
```

After the first download, set `HF_HUB_OFFLINE=1` so runs stop checking the Hub.

Or, with the venv activated: `python decide.py`.

### Output

For each query it prints the end of the rendered prompt, one probability per
label, and the decision:

```
prompt ends with: '...Return only the label defined in `Allowed labels`.<|im_end|>\n<|im_start|>assistant\n'

A          0.9999
B          0.0001
C          0.0000
D          0.0000

decision: billing (A) (0.9999)
```

---

## What you should see

Qwen2.5-1.5B-Instruct, float32, laptop CPU. The forward pass is deterministic,
so your numbers should match to about two decimals.

**`python decide.py`** (built-in example)

| Query | A billing | B technical | C account | D escalate | Decision |
|---|---|---|---|---|---|
| I was charged twice for the same subscription. | **0.9999** | 0.0001 | 0.0000 | 0.0000 | billing |

**`python decide.py data/route_tickets_examples.json`**

| Query | A billing | B technical | C account | D escalate | Decision |
|---|---|---|---|---|---|
| I don't recognize a $49 charge on my credit card statement. | **0.9999** | 0.0001 | 0.0000 | 0.0000 | billing |
| The app crashes every time I try to upload a document. | 0.0004 | **0.9996** | 0.0000 | 0.0000 | technical |
| I forgot my password and can't sign in to my account. | 0.0001 | 0.0006 | **0.9993** | 0.0000 | account |
| I want to cancel my subscription, my account was hacked and my credit card info was stolen. | 0.0164 | 0.1180 | 0.1268 | **0.7388** | escalate |

All four tickets are routed correctly. The clear-cut tickets score above 0.999.
The last ticket mixes billing, account and a cancellation threat, and the model
is much less sure (0.74). That uncertainty is useful: it is the case a
confidence threshold would send to a human.

These numbers show the model's preference, not its accuracy. Four easy tickets
say nothing about how often it is right on hard ones.

---

## Request format

A request is JSON, validated with Pydantic (`DecideRequest` in `decide.py`):

```json
{
  "task": "Route this support ticket.",
  "queries": ["I was charged twice for the same subscription."],
  "labels": [
    { "code": "A", "name": "billing",   "definition": "money: charges, refunds, invoices, payments, cards" },
    { "code": "B", "name": "technical", "definition": "the product is broken: crashes, errors, bugs" },
    { "code": "C", "name": "account",   "definition": "signing in: passwords, login, two-factor codes" },
    { "code": "D", "name": "escalate",  "definition": "anything else, or anything sensitive: legal, security, fraud" }
  ]
}
```

| Field | Meaning |
|---|---|
| `task` | What the model is deciding. |
| `queries` | One or more inputs. Each is scored on its own. |
| `labels[].code` | The token that gets scored. Keep it to **one token**, e.g. a single letter. |
| `labels[].name` | The readable name printed with the decision. |
| `labels[].definition` | What the label covers. This goes in the prompt. Clear definitions matter. |

See `data/route_tickets_examples.json` for a four-ticket example.

---

## Files

| File | Purpose |
|---|---|
| `decide.py` | The whole idea: load request, build prompt, one forward pass, softmax over labels. |
| `traps.py` | Five ways label scoring silently goes wrong, each printed live. Uses the same `MODEL_ID`. |
| `data/route_tickets_examples.json` | Example routing request with four tickets. |
| `.env.example` | `MODEL_ID` to use (any Hugging Face causal chat model). |

---

## Roadmap

- [x] `choice`: pick one label, one forward pass per query
- [ ] Label-mass check: how much of the full next-token distribution sits on the labels
- [ ] Assert that every label code is a single token
- [ ] Confidence and margin thresholds, falling back to escalate
- [ ] `score` and `noul` question types
- [ ] Batch all queries into one forward pass
- [ ] Small labelled set and an accuracy / confidently-wrong report

---

## When to score, and when to generate

| Situation | Use |
|---|---|
| The answer is one of a known, finite set | score |
| A label, route, yes/no or rating | score |
| Text a human will read | generate |
| The answer set is unknown until you see the input | generate |

---

