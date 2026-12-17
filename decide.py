import os
import argparse
from typing import List
import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase, PreTrainedModel
from pathlib import Path

from schemas import DecideRequest, load_request

def build_decide_prompt(
    tokenizer: PreTrainedTokenizerBase, 
    request: DecideRequest,
    show_labels: bool = True,
) -> List[str]:
    lines = '\n'.join(f"{label.code}={label.definition}" for label in request.labels)
    # show_labels=False exists only for traps.py: it shows what scoring unseen labels does
    labels_block = f"Allowed labels:\n{lines}\n\n" if show_labels else ""
    instruction = "Return only the label defined in `Allowed labels`." if show_labels else "Return only the label."
    input_prompts = []
    for query in request.queries:
        prompt = (
            f"Task: {request.task}\n\n"
            f"{labels_block}"
            f"Query:\n{query}\n\n"
            f"{instruction}"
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
        help="Path to the JSON request file (default: built-in example).",
    )
    
    args = parser.parse_args()

    request = load_request(args.file)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).float()
            
    decide(
        model=model,
        tokenizer=tokenizer,
        request=request,
    )
    
if __name__ == "__main__":
    main()