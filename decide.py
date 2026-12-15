import os
import json
import argparse
from typing import List
import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase, PreTrainedModel
from pydantic import BaseModel, ValidationError
from pathlib import Path

class Label(BaseModel):
    code: str
    name: str
    definition: str


class DecideRequest(BaseModel):
    task: str
    queries: List[str]
    labels: List[Label]



def load_request_from_json(file_path: Path) -> DecideRequest:
    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    try:
        return DecideRequest.model_validate(data)
    except ValidationError as exc:
        errors = "\n".join(
            f"  - {'.'.join(map(str, error['loc']))}: {error['msg']}"
            for error in exc.errors()
        )
        raise ValueError(
            f"Invalid request in '{file_path}':\n{errors}"
        ) from exc

def build_decide_prompt(
    tokenizer: PreTrainedTokenizerBase, 
    request: DecideRequest
) -> List[str]:
    lines = '\n'.join(f"{label.code}={label.definition}" for label in request.labels)
    input_prompts = []
    for query in request.queries:
        prompt = (
            f"Task: {request.task}\n\n"
            f"Allowed labels:\n{lines}\n\n"
            f"Query:\n{query}\n\n"
            f"Return only the label defined in `Allowed labels`."
        )
        
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        
        if not isinstance(prompt, str):
            raise TypeError("Expected str, got ", type(prompt).__name__)
        input_prompts.append(prompt)
    return input_prompts
    
    
def decide(
    model : PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase, 
    request: DecideRequest
):        
    model.eval()
    prompts = build_decide_prompt(
        tokenizer, 
        request
    )
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1]
            
        label_ids = [tokenizer.encode(label.code, add_special_tokens=False)[0] for label in request.labels]
        probs = torch.softmax(logits[label_ids], dim=-1)

        print(f"prompt ends with: {prompt[-200:]!r}\n")
        
        for label, p in zip(request.labels, probs.tolist()):
            print(f"{label.code:10s} {p:.4f}")

        label, p = max(
            zip(request.labels, probs.tolist()),
            key=lambda item: item[1],
        )
        print(f"\ndecision: {label.name} ({label.code}) ({p:.4f})")
    
def main() -> None:
    load_dotenv(".env")
    MODEL_ID = os.environ.get(
        "MODEL_ID",
        "Qwen/Qwen2.5-1.5B-Instruct",
    )
        
    parser = argparse.ArgumentParser(
        f"Typesafe Jev Decide Mock-Up, using {MODEL_ID}, "
        "routes a task with text queries to fixed labels via JSON request."
    )
    parser.add_argument(
        "file",
        type=Path,
        nargs="?",
        default=None,
        help="Path to the JSON request file (default: examples.json).",
    )
    
    args = parser.parse_args()

    if args.file is None:
        example_request = {
            "task": "Route this support ticket.",
            "queries": [
                "I was charged twice for the same subscription."
            ],
            "labels": [
                { "code": "A", "name": "billing", "definition": "Money: charges, refunds, invoices, payments, cards." },
                { "code": "B", "name": "technical", "definition": "The product is broken: crashes, errors, bugs, features not working." },
                { "code": "C", "name": "account", "definition": "Signing in: passwords, login, two-factor codes, locked accounts." },
                { "code": "D", "name": "escalate", "definition": "Anything else, or anything sensitive: legal, security, fraud, press, threats to cancel."}
            ],
        }
        request = DecideRequest(**example_request)
    else:
        request = load_request_from_json(args.file)

    if not request.queries:
        raise ValueError("The request must contain at least one query.")
    if not request.labels:
        raise ValueError("The request must contain at least one label.")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).float()
            
    decide(
        model=model,
        tokenizer=tokenizer,
        request=request,
    )
    
if __name__ == "__main__":
    main()