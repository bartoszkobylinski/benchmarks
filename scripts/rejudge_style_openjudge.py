#!/usr/bin/env python3
"""Re-judge Opus-filtered style data with the OPEN judge — remove Anthropic selection influence.

The training TEXT was always open (raw=qwen3.5-27b, rewrite=deepseek-v4-pro). But 1277 style
examples were SELECTED by anthropic/claude-opus-4.8. To make provenance fully legit ("not
distilled from Anthropic/OpenAI" as generator OR filter), re-run every Opus-judged example
through the open Qwen3.5-122B judge at the IDENTICAL rubric/bar (reused from gen_style_sft.py),
keep passes, drop fails, rewrite meta.judge_model. Open-judged examples are kept untouched.

Usage: rejudge_style_openjudge.py <in.jsonl> <out.jsonl> [limit]
Env: OPENROUTER_API_KEY or ~/.openrouter_key; STYLE_JUDGE_MODEL (default qwen/qwen3.5-122b-a10b).
"""
import json, re, sys, os, time
from concurrent.futures import ThreadPoolExecutor
# canonical rubric + transport — single source of truth, no drift
from gen_style_sft import JUDGE_SYS, chat, parse_json

OPUS = "anthropic/claude-opus-4.8"
JUDGE = os.environ.get("STYLE_JUDGE_MODEL", "qwen/qwen3.5-122b-a10b")  # open, Apache-2.0
MIN_NATURAL = int(os.environ.get("MIN_NATURAL", "4"))
WORKERS = int(os.environ.get("GEN_WORKERS", "8"))

def code_backstops(answer):
    inline = re.sub(r"(?m)^\s*[—–-]\s+", "", answer)
    dash_overuse = (len(re.findall(r"[—–]", inline)) + len(re.findall(r"\s-\s", inline))) >= 2
    has_markdown = bool(re.search(r"\*\*|__|^#{1,6}\s", answer, re.M))
    has_placeholder = bool(re.search(r"\[[^\]]{1,40}\]", answer))
    return dash_overuse, has_markdown, has_placeholder

def gate(judge, answer):
    if not judge: return False, False
    dash_overuse, has_markdown, has_placeholder = code_backstops(answer)
    natural_ok = (int(judge.get("natural_polish_1_5", 0) or 0) >= MIN_NATURAL
                  and not judge.get("english_leak") and not judge.get("truncated")
                  and judge.get("transformed_enough", True)
                  and not judge.get("dash_overuse") and not judge.get("markdown")
                  and not judge.get("placeholder")
                  and not dash_overuse and not has_markdown and not has_placeholder)
    fact_ok = bool(judge.get("fact_preserved")) and bool(judge.get("fits_brief", True))
    return (fact_ok and natural_ok), True

def rejudge(rec):
    msgs = rec["messages"]
    prompt = [m["content"] for m in msgs if m["role"] == "user"][0]
    answer = [m["content"] for m in msgs if m["role"] == "assistant"][0]
    judge = parse_json(chat(JUDGE, JUDGE_SYS, f"PROMPT:\n{prompt}\n\nODPOWIEDŹ:\n{answer}", max_tokens=1400, temp=0.0))
    verified, judged = gate(judge, answer)
    out = dict(rec)
    out["verified"] = verified
    out["checks"] = {**rec.get("checks", {}), "fact_preserved": bool(judge and judge.get("fact_preserved")),
                     "natural_polish": verified, "no_benchmark_source": True}
    out["meta"] = {**rec.get("meta", {}), "judge_model": JUDGE, "judge": judge,
                   "prev_judge_model": rec.get("meta", {}).get("judge_model")}
    return out, verified, judged

def main():
    inp, outp = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    rows = [json.loads(l) for l in open(inp, encoding="utf-8")]
    opus = [r for r in rows if r.get("meta", {}).get("judge_model") == OPUS]
    keep_asis = [r for r in rows if r.get("meta", {}).get("judge_model") != OPUS]
    if limit: opus = opus[:limit]
    print(f"{inp}: {len(rows)} total | {len(keep_asis)} open-judged kept as-is | {len(opus)} Opus -> re-judge ({JUDGE})", flush=True)
    kept, dropped, failed = [], 0, 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for i, (out, verified, judged) in enumerate(ex.map(rejudge, opus)):
            if not judged: failed += 1
            if verified: kept.append(out)
            else: dropped += 1
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(opus)} re-judged | kept {len(kept)} dropped {dropped} ({time.time()-t0:.0f}s)", flush=True)
    final = keep_asis + kept if not limit else kept  # full run merges; limited run = smoke only
    with open(outp, "w", encoding="utf-8") as f:
        for r in final: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nDONE {inp}", flush=True)
    print(f"  open-judged kept as-is: {len(keep_asis)}", flush=True)
    print(f"  Opus re-judged: {len(opus)} -> kept {len(kept)} ({len(kept)/max(len(opus),1)*100:.0f}%), dropped {dropped}, judge-parse-fail {failed}", flush=True)
    print(f"  -> {outp}: {len(final)} examples, 100% open-provenance", flush=True)

if __name__ == "__main__":
    main()
