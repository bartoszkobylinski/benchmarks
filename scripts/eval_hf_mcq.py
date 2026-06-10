#!/usr/bin/env python3
"""Mini-eval MCQ: baza vs baza+adapter w JEDNYM ładowaniu (smoke test Fazy 2).

Mierzy accuracy na held-out JSONL (nasz format). Thinking wyłączony, robust extraction.
Usage: BASE_MODEL=Qwen/Qwen3.5-9B eval_hf_mcq.py <heldout.jsonl> [adapter_dir]
"""
import os, sys, json, re, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-9B")
DATA  = sys.argv[1]
ADAPTER = sys.argv[2] if len(sys.argv) > 2 else None
L = "ABCD"
rows = [json.loads(l) for l in open(DATA, encoding="utf-8")]

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None: tok.pad_token = tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
try:
    base = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
except (ValueError, KeyError):
    from transformers import AutoModelForImageTextToText
    base = AutoModelForImageTextToText.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
base.eval()

def prompt_for(ex):
    opts = "\n".join(f"{L[i]}. {o}" for i, o in enumerate(ex["options"]))
    msgs = [{"role": "system", "content": "Odpowiadasz na pytania wielokrotnego wyboru. Podaj wyłącznie literę poprawnej odpowiedzi (A, B, C lub D)."},
            {"role": "user", "content": f"Pytanie: {ex['question']}\n{opts}"}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def evaluate(model, tag, debug=0):
    ok = 0
    for i, ex in enumerate(rows):
        ids = tok(prompt_for(ex), return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=12, do_sample=False, pad_token_id=tok.pad_token_id)
        gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.findall(r"[ABCD]", gen.upper())
        if m and m[0] == L[ex["answer"]]:
            ok += 1
        if i < debug:
            print(f"  [{tag} #{i}] gen={gen!r} -> {m[0] if m else '?'} (gold {L[ex['answer']]})", flush=True)
    pct = ok / len(rows) * 100
    print(f"{tag}: {ok}/{len(rows)} = {pct:.1f}%", flush=True)
    return pct

b = evaluate(base, "BAZA", debug=3)
if ADAPTER:
    from peft import PeftModel
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()
    a = evaluate(model, "BAZA+ADAPTER", debug=3)
    print(f"\nΔ = {a - b:+.1f} pp  (baza {b:.1f}% -> adapter {a:.1f}%)", flush=True)
