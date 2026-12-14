import os
import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase, PreTrainedModel


load_dotenv('.env')

MODEL_ID = os.environ.get('MODEL_ID') or "Qwen/Qwen2.5-1.5B-Instruct"


print(MODEL_ID)


CHOICES = {
    "A": ("billing", "money: charges, refunds, invoices, payments, cards"),
    "B": ("technical", "the product is broken: crashes, errors, bugs, features not working"),
    "C": ("account", "signing in: passwords, login, two-factor codes, locked accounts"),
    "D": ("escalate", "anything else, or anything sensitive: legal, security, fraud, press, threats to cancel"),
}

TICKET = "I was charged twice for the same subscription."


def build_decide_prompt(tokenizer: PreTrainedTokenizerBase, ticket: str) -> str:
    lines = '\n'.join(f"{label}={desc}" for label, (tag, desc) in CHOICES.items())
    prompt = (
        f"Route this support ticket.\n\n"
        f"Ticket:\n{ticket}\n\n"
        f"Allowed labels:\n{lines}\n\n"
        f"Return only the label."
    )
    
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    
    if not isinstance(prompt, str):
        raise TypeError("Expected str, got ", type(prompt).__name__)
    
    return prompt
    
    
def main() -> None:
    tokenizer : PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(MODEL_ID)
    model : PreTrainedModel = AutoModelForCausalLM.from_pretrained(MODEL_ID).float()
     
    model.eval()
    prompt = build_decide_prompt(tokenizer, TICKET)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    
    
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1]
        
    label_ids = [tokenizer.encode(label, add_special_tokens=False)[0] for label in CHOICES]
    probs = torch.softmax(logits[label_ids], dim=-1)  # softmax across FOUR entries only

    print(f"prompt ends with: {prompt[-24:]!r}\n")
    for (team, _), p in zip(CHOICES.values(), probs.tolist()):
        print(f"{team:10s} {p:.4f}")

    (team, _), p = max(zip(CHOICES.values(), probs.tolist()), key=lambda kv: kv[1])
    print(f"\ndecision: {team}  ({p:.4f})")
    
    
    
if __name__ == "__main__":
    main()