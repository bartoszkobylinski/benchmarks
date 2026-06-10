#!/usr/bin/env python3
"""HumanEval pass@1 via HF transformers — the GEN+EXEC gate (reusable for base/slayer).
Loads --model (+ optional --adapter LoRA), generates greedy, executes tests in a subprocess.
NOTE: executes model-generated code with a per-task timeout (standard HumanEval caveat; run on a box you trust).

Usage:
  python3 bench/humaneval_hf.py --model speakleash/Bielik-11B-v3.0-Instruct
  python3 bench/humaneval_hf.py --model Qwen/Qwen3.5-27B [--adapter kacperwikiel/slayer-style-qwen3.5-27b-ep3]
"""
import argparse, json, re, gzip, urllib.request, subprocess, time, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

URL = "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz"
SYS = ("You are an expert Python programmer. Complete the given function. "
       "Return ONLY one ```python code block containing the COMPLETE function "
       "(including the def line and any needed imports). No explanation.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--no-think", action="store_true", help="pass enable_thinking=False to chat template")
    a = ap.parse_args()

    print(f"[load] {a.model} adapter={a.adapter or '-'}", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype="auto", device_map={"": 0}, trust_remote_code=True)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    dev = next(model.parameters()).device

    raw = gzip.decompress(urllib.request.urlopen(URL, timeout=60).read()).decode()
    problems = [json.loads(l) for l in raw.splitlines() if l.strip()]
    if a.n:
        problems = problems[:a.n]
    print(f"model={a.model} adapter={a.adapter or '-'} n={len(problems)}", flush=True)

    tmpl_kw = {"enable_thinking": False} if a.no_think else {}

    def gen(prompt):
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt", **tmpl_kw).to(dev)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

    def extract(t):
        m = re.search(r"```(?:python)?\s*(.*?)```", t, re.S)
        return (m.group(1) if m else t).strip()

    ok = 0
    t0 = time.time()
    for i, p in enumerate(problems, 1):
        try:
            code = extract(gen(p["prompt"]))
            if f"def {p['entry_point']}" not in code:
                code = p["prompt"] + code
            prog = code + "\n\n" + p["test"] + f"\ncheck({p['entry_point']})\n"
            r = subprocess.run([sys.executable, "-c", prog], capture_output=True, timeout=15)
            passed = r.returncode == 0
        except Exception:
            passed = False
        ok += passed
        if i % 20 == 0 or i == len(problems):
            print(f"  {i}/{len(problems)} pass@1={ok/i:.3f} ({time.time()-t0:.0f}s)", flush=True)

    print(f"\n=== {a.model} {'+'+a.adapter if a.adapter else ''} "
          f"HumanEval pass@1 = {ok}/{len(problems)} = {ok/len(problems):.3f} ===", flush=True)


if __name__ == "__main__":
    main()
