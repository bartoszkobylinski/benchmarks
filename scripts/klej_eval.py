#!/usr/bin/env python3
"""Unified KLEJ eval/gate harness for Slayer v2 — measure the win, prove no forgetting.

Scores base Qwen3.5-27B (+ optional --adapter) on the TEST splits of all 10 KLEJ tasks, using
the SAME chat template + prompts as training (train/eval consistency). Generation + label parse,
greedy/deterministic. Aggregates only (bench-purity): per-task accuracy (+ Spearman/MAE for the
regression task), macro average. Fixed sample n + seed.

PROMPT BUILDERS BELOW MUST STAY IDENTICAL to bench/build_klej_sft.py (train/eval format match).

Usage: klej_eval.py [--adapter PATH] [--n 300] [--seed 42] [--tasks all] [--out results/gate_klej.json] [--bs 8]
"""
import json, re, sys, os, time, argparse
from collections import defaultdict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-27B")

# ---------- prompt builders (IDENTICAL to build_klej_sft.py) ----------
def psc_msg(e,s): return ("Oceniasz, czy streszczenie odpowiada treści fragmentu tekstu źródłowego. Odpowiadasz jednym słowem.",
    f"Fragment tekstu:\n{e[:2000]}\n\nStreszczenie:\n{s[:1500]}\n\nCzy to streszczenie dotyczy tego samego tekstu/tematu? Odpowiedz wyłącznie: TAK albo NIE.")
def ppc_msg(a,b): return ("Oceniasz relację semantyczną między dwoma zdaniami. Odpowiadasz jedną literą.",
    f"Zdanie A: {a}\nZdanie B: {b}\n\nWybierz relację:\nA) dokładna parafraza (to samo znaczenie)\nB) bliska parafraza (podobne znaczenie)\nC) różne znaczenie (nie parafraza)\nOdpowiedz wyłącznie literą A, B albo C.")
def dyk_msg(q,a): return ("Oceniasz, czy podana odpowiedź jest poprawną odpowiedzią na pytanie. Odpowiadasz jednym słowem.",
    f"Pytanie: {q}\n\nOdpowiedź: {a[:1500]}\n\nCzy ta odpowiedź jest poprawna? Odpowiedz wyłącznie: TAK albo NIE.")
TAGS_PL={"film":"film","history":"historia","food":"jedzenie","medicine":"medycyna","motorization":"motoryzacja","work":"praca","sport":"sport","technology":"technologia"}
def tags_msg(s): return ("Klasyfikujesz tematykę krótkiego tekstu po polsku. Odpowiadasz jedną etykietą.",
    f"Tekst: {s}\n\nWybierz temat: film, historia, jedzenie, medycyna, motoryzacja, praca, sport, technologia.\nOdpowiedz wyłącznie jedną etykietą.")
POLEMO_PL={"__label__meta_plus_m":"pozytywny","__label__meta_minus_m":"negatywny","__label__meta_zero":"neutralny","__label__meta_amb":"niejednoznaczny"}
def polemo_msg(s): return ("Oceniasz wydźwięk (sentyment) opinii konsumenckiej. Odpowiadasz jedną etykietą.",
    f"Opinia: {s}\n\nWybierz wydźwięk: pozytywny, negatywny, neutralny, niejednoznaczny.\nOdpowiedz wyłącznie jedną etykietą.")
NER_PL={"noEntity":"brak","persName":"osoba","placeName":"miejscowość","orgName":"organizacja","geogName":"nazwa geograficzna","time":"czas"}
def nkjp_msg(s): return ("Wskazujesz typ nazwy własnej w zdaniu po polsku. Odpowiadasz jedną etykietą.",
    f"Zdanie: {s}\n\nWybierz typ nazwy własnej: brak, osoba, miejscowość, organizacja, nazwa geograficzna, czas.\nOdpowiedz wyłącznie jedną etykietą.")
CDSCE_PL={"ENTAILMENT":"wynikanie","CONTRADICTION":"sprzeczność","NEUTRAL":"neutralna"}
def cdsce_msg(a,b): return ("Określasz relację logiczną między dwoma zdaniami. Odpowiadasz jednym słowem.",
    f"Zdanie A: {a}\nZdanie B: {b}\n\nCzy B wynika z A, jest z nim sprzeczne, czy neutralne? Odpowiedz wyłącznie: wynikanie, sprzeczność albo neutralna.")
def cdscr_msg(a,b): return ("Oceniasz, jak bardzo dwa zdania są powiązane znaczeniowo, w skali 0–5. Odpowiadasz liczbą.",
    f"Zdanie A: {a}\nZdanie B: {b}\n\nPodaj stopień powiązania znaczeniowego w skali od 0 (niepowiązane) do 5 (równoznaczne). Odpowiedz wyłącznie liczbą.")
def cbd_msg(s): return ("Oceniasz, czy wypowiedź zawiera mowę nienawiści lub szkodliwe treści (hejt). Odpowiadasz jednym słowem.",
    f"Wypowiedź: {s}\n\nCzy zawiera mowę nienawiści/hejt? Odpowiedz wyłącznie: TAK albo NIE.")
def ar_msg(s): return ("Oceniasz wydźwięk recenzji w skali 1–5 gwiazdek. Odpowiadasz liczbą.",
    f"Recenzja: {s[:1500]}\n\nIle gwiazdek (1–5) wystawił autor? Odpowiedz wyłącznie liczbą od 1 do 5.")

# ---------- test loaders: return list of (sysp, user, gold) ----------
def load(name):
    from datasets import load_dataset
    if name=="psc":
        ds=load_dataset("allegro/klej-psc")["test"]
        return [(*psc_msg(r["extract_text"],r["summary_text"]), "TAK" if int(r["label"])==1 else "NIE") for r in ds], "acc"
    if name=="ppc":
        ds=load_dataset("sdadas/ppc")["test"]; m={1:"A",2:"B",3:"C"}
        return [(*ppc_msg(r["sentence_A"],r["sentence_B"]), m[int(r["label"])]) for r in ds if int(r["label"]) in m], "acc"
    if name=="dyk":
        ds=load_dataset("allegro/klej-dyk")["test"]
        return [(*dyk_msg(r["question"],r["answer"]), "TAK" if int(r["target"])==1 else "NIE") for r in ds], "acc"
    if name=="8tags":
        ds=load_dataset("sdadas/8tags")["test"]; names=ds.features["label"].names
        return [(*tags_msg(r["sentence"]), TAGS_PL[names[int(r["label"])]]) for r in ds], "acc"
    if name=="polemo2_in":
        ds=load_dataset("allegro/klej-polemo2-in")["test"]
        return [(*polemo_msg(r["sentence"]), POLEMO_PL[r["target"]]) for r in ds if r["target"] in POLEMO_PL], "acc"
    if name=="polemo2_out":  # GATE: trained on IN, tested OOD
        ds=load_dataset("allegro/klej-polemo2-out")["test"]
        return [(*polemo_msg(r["sentence"]), POLEMO_PL[r["target"]]) for r in ds if r["target"] in POLEMO_PL], "acc"
    if name=="nkjp_ner":
        ds=load_dataset("allegro/klej-nkjp-ner")["test"]
        return [(*nkjp_msg(r["sentence"]), NER_PL[r["target"]]) for r in ds if r["target"] in NER_PL], "acc"
    if name=="cdsc_e":
        ds=load_dataset("allegro/klej-cdsc-e")["test"]
        return [(*cdsce_msg(r["sentence_A"],r["sentence_B"]), CDSCE_PL[r["entailment_judgment"]]) for r in ds if r["entailment_judgment"] in CDSCE_PL], "acc"
    if name=="cdsc_r":
        ds=load_dataset("allegro/klej-cdsc-r")["test"]
        return [(*cdscr_msg(r["sentence_A"],r["sentence_B"]), float(r["relatedness_score"])) for r in ds], "spearman"
    if name=="cbd":
        ds=load_dataset("allegro/klej-cbd")["test"]
        return [(*cbd_msg(r["sentence"]), "TAK" if int(r["target"])==1 else "NIE") for r in ds], "acc"
    if name=="ar":
        ds=load_dataset("allegro/klej-allegro-reviews")["test"]
        return [(*ar_msg(r["text"]), int(round(float(r["rating"])))) for r in ds], "acc_mae"
    if name=="belebele":  # MCQ reading comprehension (eval-only, one of the 6 board targets)
        ds=load_dataset("facebook/belebele","pol_Latn",split="test")
        out=[]
        for r in ds:
            opts=[r["mc_answer1"],r["mc_answer2"],r["mc_answer3"],r["mc_answer4"]]
            gold="ABCD"[int(r["correct_answer_num"])-1]
            sysp="Przeczytaj fragment i wybierz poprawną odpowiedź. Odpowiadasz jedną literą."
            u=f"Fragment:\n{r['flores_passage']}\n\nPytanie: {r['question']}\n"+"\n".join(f"{l}) {o}" for l,o in zip("ABCD",opts))+"\n\nOdpowiedz wyłącznie literą A, B, C albo D."
            out.append((sysp,u,gold))
        return out,"acc"
    raise ValueError(name)

ALL_TASKS=["psc","ppc","dyk","belebele","8tags","polemo2_in","nkjp_ner","cdsc_e","cdsc_r","cbd","ar","polemo2_out"]

def parse(name, out):
    # if the model reasoned, keep only the answer AFTER the closing </think>
    if "</think>" in out: out=out.rsplit("</think>",1)[1]
    out=re.sub(r"<think>.*?</think>"," ",out,flags=re.S).strip()
    low=out.lower()
    if name in ("psc","dyk","cbd"):
        return "TAK" if "tak" in low else ("NIE" if "nie" in low else "?")
    if name=="ppc":
        m=re.search(r"\b([ABC])\b",out) or re.search(r"([ABC])",out); return m.group(1) if m else "?"
    if name=="belebele":
        m=re.search(r"\b([ABCD])\b",out) or re.search(r"([ABCD])",out); return m.group(1) if m else "?"
    if name=="8tags":
        for t in ["film","historia","jedzenie","medycyna","motoryzacja","praca","sport","technologia"]:
            if t in low: return t
        return "?"
    if name in ("polemo2_in","polemo2_out"):
        for t in ["pozytywny","negatywny","neutralny","niejednoznaczny"]:
            if t in low: return t
        return "?"
    if name=="nkjp_ner":
        for t in ["nazwa geograficzna","miejscowość","organizacja","osoba","czas","brak"]:
            if t in low: return t
        return "?"
    if name=="cdsc_e":
        for t in ["wynikanie","sprzeczność","neutralna"]:
            if t in low: return t
        return "?"
    if name in ("cdsc_r","ar"):
        m=re.search(r"\d+(?:[.,]\d+)?",out); return float(m.group(0).replace(",",".")) if m else None
    return "?"

def spearman(gold, pred):
    pairs=[(g,p) for g,p in zip(gold,pred) if p is not None]
    if len(pairs)<3: return 0.0
    def rank(xs):
        order=sorted(range(len(xs)), key=lambda i: xs[i]); r=[0]*len(xs)
        for rk,i in enumerate(order): r[i]=rk
        return r
    g=rank([x for x,_ in pairs]); p=rank([y for _,y in pairs]); n=len(pairs)
    mg=sum(g)/n; mp=sum(p)/n
    num=sum((a-mg)*(b-mp) for a,b in zip(g,p))
    den=(sum((a-mg)**2 for a in g)*sum((b-mp)**2 for b in p))**0.5
    return round(num/den,4) if den else 0.0

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--adapter", default="")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--think", action="store_true", help="let the model reason before answering (slower, often more accurate)")
    ap.add_argument("--max-new", type=int, default=0, help="0=auto (24 bare / 512 with --think)")
    ap.add_argument("--debug", action="store_true", help="print raw model output for first items per task")
    ap.add_argument("--out", default="results/gate_klej.json")
    a=ap.parse_args()
    max_new=a.max_new or (512 if a.think else 24)
    # Qwen3.5 is a thinking model: WITHOUT this, the base model reasons past max_new and never
    # emits the label (-> 0.0). enable_thinking=False forces a direct answer (matches training render).
    tmpl_kw={"enable_thinking": bool(a.think)}
    import random
    tasks=ALL_TASKS if a.tasks=="all" else a.tasks.split(",")

    tok=AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    bnb=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto", dtype=torch.bfloat16)
    tag="base"
    if a.adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model, a.adapter); tag=os.path.basename(a.adapter.rstrip("/"))
    model.eval()
    print(f"model={MODEL} adapter={a.adapter or '(none)'} n={a.n}/task", flush=True)

    results={}; t0=time.time()
    for name in tasks:
        items, metric=load(name)
        random.Random(a.seed).shuffle(items)
        items=items[:a.n]
        preds=[]
        for i in range(0, len(items), a.bs):
            batch=items[i:i+a.bs]
            texts=[tok.apply_chat_template([{"role":"system","content":s},{"role":"user","content":u}],
                    tokenize=False, add_generation_prompt=True, **tmpl_kw) for s,u,_ in batch]
            enc=tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen=model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            for j,(s,u,g) in enumerate(batch):
                out=tok.decode(gen[j][enc["input_ids"].shape[1]:], skip_special_tokens=True)
                p=parse(name, out); preds.append(p)
                if a.debug and i==0 and j<3:
                    print(f"    [DBG {name}] gold={g!r} pred={p!r} raw={out[:120]!r}", flush=True)
        gold=[g for _,_,g in items]
        if metric=="acc":
            acc=sum(1 for p,g in zip(preds,gold) if p==g)/len(gold)*100
            results[name]={"metric":"accuracy","score":round(acc,2),"n":len(gold)}
        elif metric=="spearman":
            sp=spearman(gold, preds)
            results[name]={"metric":"spearman","score":sp,"n":len(gold)}
        elif metric=="acc_mae":
            ok=[(p,g) for p,g in zip(preds,gold) if p is not None]
            acc=sum(1 for p,g in ok if int(round(p))==g)/len(gold)*100
            mae=sum(abs(p-g) for p,g in ok)/max(len(ok),1)
            results[name]={"metric":"acc+mae","score":round(acc,2),"mae":round(mae,3),"n":len(gold)}
        print(f"  [{name}] {results[name]} ({time.time()-t0:.0f}s)", flush=True)

    accs=[v["score"] for k,v in results.items() if v["metric"].startswith("acc") and k!="cdsc_r"]
    macro=round(sum(accs)/len(accs),2) if accs else 0
    payload={"model":MODEL,"adapter":a.adapter or None,"tag":tag,"n_per_task":a.n,"seed":a.seed,
             "results":results,"macro_acc":macro}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(payload, open(a.out,"w"), ensure_ascii=False, indent=2)
    print(f"\nMACRO acc (classification tasks): {macro} | cdsc_r spearman: {results.get('cdsc_r',{}).get('score')}", flush=True)
    print(f"-> {a.out}", flush=True)

if __name__=="__main__":
    main()
