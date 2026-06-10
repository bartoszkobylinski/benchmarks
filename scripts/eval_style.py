#!/usr/bin/env python3
"""Generuj odpowiedzi modelu (base albo base+adapter) na promptach eval. Na podzie/GPU.

Potem lokalnie: pl_quality.py (LanguageTool) + sędzia LLM porównują styl base vs dostrojony,
a próbka regresji sprawdza, czy nie spadła wiedza.

Usage (na podzie):
  # dostrojony (z adapterem):
  ADAPTER=/workspace/out/style-v1-bf16/checkpoint-50 python3 eval_style.py holdout_v1.jsonl out_tuned.jsonl
  # baza (bez adaptera, do porównania):
  python3 eval_style.py holdout_v1.jsonl out_base.jsonl
"""
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-27B")
ADAPTER = os.environ.get("ADAPTER", "")
DATA = sys.argv[1] if len(sys.argv) > 1 else "holdout_v1.jsonl"
OUT = sys.argv[2] if len(sys.argv) > 2 else "eval_out.jsonl"
LIMIT = int(os.environ.get("LIMIT", "60"))
MAXNEW = int(os.environ.get("MAX_NEW", "400"))

# kilka pytań regresji wiedzy (faktologia), żeby sprawdzić że styl-tuning nie zepsuł wiedzy
REGRESSION = [
    "Ile to jest 17 * 23? Podaj sam wynik.",
    "Kto napisał Pana Tadeusza?",
    "Wymień stolice: Polski, Niemiec, Francji.",
    "Co jest większe: 9.11 czy 9.9?",
    "Rozwiń skrót PKB i wyjaśnij w jednym zdaniu.",
]


def load_prompts(path):
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        m = d.get("messages", [])
        q = next((x["content"] for x in m if x["role"] == "user"), "")
        if q:
            out.append({"task": d.get("task", ""), "domain": d.get("meta", {}).get("domain", ""), "prompt": q})
    return out[:LIMIT]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    # bulletproof GPU: ładuj low_cpu_mem, potem jawnie .to("cuda") (device_map bywa offloaduje na CPU)
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model = model.to("cuda")
    print(f"model na: {next(model.parameters()).device}", flush=True)
    tag = "base"
    if ADAPTER:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER)
        tag = os.path.basename(ADAPTER.rstrip("/"))
    model.eval()

    items = load_prompts(DATA) + [{"task": "regression", "domain": "wiedza", "prompt": q} for q in REGRESSION]
    print(f"[{tag}] generuję {len(items)} odpowiedzi…", flush=True)

    with open(OUT, "w", encoding="utf-8") as f:
        for i, it in enumerate(items):
            msgs = [{"role": "user", "content": it["prompt"]}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
            with torch.no_grad():
                out = model.generate(**ids, max_new_tokens=MAXNEW, do_sample=False,
                                     temperature=None, top_p=None, pad_token_id=tok.eos_token_id)
            ans = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            rec = {"variant": tag, "task": it["task"], "domain": it["domain"],
                   "prompt": it["prompt"], "answer": ans}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(items)}", flush=True)
    print(f"DONE -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
