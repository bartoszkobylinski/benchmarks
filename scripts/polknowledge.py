#!/usr/bin/env python3
"""PolKnowledge bench — eval wiedzy o Polsce (długi ogon), faza 0 planu v3.

Mierzy wiedzę, której Open PL LLM Leaderboard NIE mierzy (lokalne realia, prawo, regionalia, idiomy).
Funkcja: (1) wymiaruje CPT (ile wiedzy brakuje, w jakich domenach), (2) held-out asset do re-evalu po CPT.

  --gen   : teacher (deepseek-v4-pro) generuje pytania+gold; NIEZALEŻNY otwarty weryfikator
            (gpt-oss-120b przez proxy) potwierdza poprawność → tylko zweryfikowane trafiają do benchu.
  --eval M: model M odpowiada na bench; weryfikator ocenia trafność vs gold → accuracy per domena.

CZYSTOŚĆ: bench jest held-out, NIE wchodzi do treningu; dedup vs runs/test_atoms.txt.
Provenance: teacher deepseek (MIT), weryfikator gpt-oss-120b (otwarte wagi) — niezależny od teachera.

Usage:
  OPENROUTER_API_KEY=... python3 bench/polknowledge.py --gen --per 8
  python3 bench/polknowledge.py --eval "deepseek/deepseek-v4-pro"
"""
import os, sys, json, time, hashlib, argparse, urllib.request, re

OR_API = "https://openrouter.ai/api/v1/chat/completions"
PROXY = os.environ.get("MODEL_PROXY", "http://localhost:8317/v1/chat/completions")
TEACHER = os.environ.get("GEN_MODEL", "deepseek/deepseek-v4-pro")
VERIFIER = os.environ.get("VERIFY_MODEL", "gpt-oss-120b-medium")  # otwarty, niezależny od teachera
OR_KEY = os.environ.get("OPENROUTER_API_KEY") or (
    open(os.path.expanduser("~/.openrouter_key")).read().strip()
    if os.path.exists(os.path.expanduser("~/.openrouter_key")) else "")
BENCH = "slayer-data/polknowledge/bench.jsonl"
ATOMS_F = "runs/test_atoms.txt"

# Długi ogon wiedzy o Polsce — to, czego model bazowy może NIE wiedzieć
DOMAINS = {
 "historia": "historia Polski: wydarzenia, postacie, daty, traktaty, instytucje historyczne",
 "prawo": "polskie prawo: kodeksy, instytucje, procedury, konstytucja, organy państwa",
 "geografia": "geografia Polski: miasta, rzeki, regiony, parki narodowe, szczyty, jeziora",
 "regionalia": "regionalia i lokalne realia: gwary, potrawy regionalne, zwyczaje, lokalne fakty",
 "idiomy": "polskie idiomy, frazeologizmy, przysłowia — znaczenie i użycie",
 "kultura": "kultura polska: literatura, film, muzyka, malarstwo, teatr, tradycje",
 "wspolczesnosc": "współczesna Polska: instytucje, system polityczny, niedawne fakty, gospodarka",
 "nauka": "polski kontekst nauki i techniki: polscy naukowcy, wynalazki, uczelnie",
}

def call(api, model, sysp, usr, key=None, maxt=1500, temp=0.4):
    body = {"model": model, "temperature": temp, "max_tokens": maxt, "messages":
            [{"role": "system", "content": sysp}, {"role": "user", "content": usr}]}
    if "openrouter" in api:
        body["reasoning"] = {"enabled": False}
    hdr = {"Content-Type": "application/json"}
    if key: hdr["Authorization"] = "Bearer " + key
    req = urllib.request.Request(api, data=json.dumps(body).encode(), headers=hdr)
    for a in range(4):
        try:
            return json.loads(urllib.request.urlopen(req, timeout=120).read())["choices"][0]["message"]["content"]
        except Exception as e:
            if a == 3: print("  call err:", str(e)[:80], flush=True); return ""
            time.sleep(2 * (a + 1))
    return ""

def teacher(sysp, usr, **k): return call(OR_API, TEACHER, sysp, usr, key=OR_KEY, **k)
def verify(sysp, usr, **k): return call(PROXY, VERIFIER, sysp, usr, **k)

def pjson(s):
    m = re.search(r"[\[{].*[\]}]", s, re.S)
    if not m: return None
    try: return json.loads(m.group(0))
    except Exception: return None

def norm(s): return " ".join(str(s).lower().split())

def cmd_gen(per):
    atoms = [t.strip() for t in open(ATOMS_F)] if os.path.exists(ATOMS_F) else []
    atoms = [t for t in atoms if 20 <= len(t) <= 200]
    os.makedirs(os.path.dirname(BENCH), exist_ok=True)
    rows, seen = [], set()
    if os.path.exists(BENCH):
        for ln in open(BENCH):
            try: r = json.loads(ln); rows.append(r); seen.add(hashlib.sha1(norm(r["question"]).encode()).hexdigest())
            except Exception: pass
    gen_sys = ("Tworzysz pytania sprawdzające WIEDZĘ o Polsce (długi ogon — rzeczy, których słabszy model może nie znać). "
               "Pytania konkretne, z JEDNOZNACZNĄ, weryfikowalną odpowiedzią. Naturalna polszczyzna, bez nadużycia myślników. Zwracasz TYLKO JSON.")
    ver_sys = ("Jesteś niezależnym weryfikatorem faktów o Polsce. Oceniasz, czy podana odpowiedź na pytanie jest "
               "MERYTORYCZNIE POPRAWNA i jednoznaczna. Zwracasz TYLKO JSON: {\"correct\": true/false, \"why\": \"...\"}.")
    for dom, desc in DOMAINS.items():
        have = sum(1 for r in rows if r.get("domain") == dom); rounds = 0
        while have < per and rounds < 8:
            rounds += 1
            usr = (f"Wygeneruj {min(per, 6)} pytań z domeny: {desc}\nFormat: tablica JSON obiektów "
                   "{\"question\": <pytanie>, \"gold\": <krótka jednoznaczna odpowiedź>}. Tylko tablica.")
            arr = pjson(teacher(gen_sys, usr)) or []
            for ex in arr:
                if not isinstance(ex, dict): continue
                q = (ex.get("question") or "").strip(); g = (ex.get("gold") or "").strip()
                if not q or not g: continue
                h = hashlib.sha1(norm(q).encode()).hexdigest()
                if h in seen: continue
                nb = norm(q + " " + g)
                if any(at in nb for at in atoms): continue  # anti-contamination
                v = pjson(verify(ver_sys, f"Pytanie: {q}\nOdpowiedź: {g}\nCzy poprawna?")) or {}
                if not v.get("correct"): continue            # keep only INDEPENDENTLY verified
                seen.add(h); rows.append({"domain": dom, "question": q, "gold": g, "verified_by": VERIFIER}); have += 1
            with open(BENCH, "w") as f:
                for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"  [{dom}] {have}/{per} zweryfikowanych", flush=True)
    print(f"[polknowledge] bench: {len(rows)} pytań -> {BENCH}", flush=True)

def cmd_eval(model, api=None, mkey=None, label=None, out=None):
    rows = [json.loads(l) for l in open(BENCH)]
    ver_sys = ("Oceniasz, czy odpowiedź modelu jest zgodna z odpowiedzią wzorcową (gold). Akceptuj synonimy/parafrazy. "
               "Zwracasz TYLKO JSON: {\"match\": true/false}.")
    if api is None:                      # auto: openrouter if "/", else local proxy
        api = OR_API if "/" in model else PROXY
        mkey = OR_KEY if "/" in model else None
    by_dom, detail = {}, []
    for i, r in enumerate(rows):
        ans = call(api, model, "Odpowiadasz zwięźle i rzeczowo po polsku.", r["question"], key=mkey, maxt=200)
        v = pjson(verify(ver_sys, f"Pytanie: {r['question']}\nGold: {r['gold']}\nModel: {ans}")) or {}
        ok = bool(v.get("match"))
        by_dom.setdefault(r["domain"], []).append(ok)
        detail.append({"domain": r["domain"], "q": r["question"], "gold": r["gold"], "ans": ans, "ok": ok})
        if (i + 1) % 10 == 0: print(f"  {i+1}/{len(rows)}", flush=True)
    name = label or model
    print(f"\n=== PolKnowledge: {name} ===")
    res_by_dom, tot = {}, []
    for d, res in sorted(by_dom.items()):
        acc = round(100 * sum(res) / len(res), 1); tot += res; res_by_dom[d] = {"acc": acc, "n": len(res)}
        print(f"  {d:16} {acc:5.1f}%  (n={len(res)})")
    overall = round(100 * sum(tot) / len(tot), 1)
    print(f"  {'OGÓŁEM':16} {overall:5.1f}%  (n={len(tot)})")
    if out:
        json.dump({"model": name, "overall": overall, "by_domain": res_by_dom, "detail": detail},
                  open(out, "w"), ensure_ascii=False, indent=2)
        print("zapisano ->", out)
    return res_by_dom, overall

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true"); ap.add_argument("--per", type=int, default=8)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--api", default=None, help="endpoint modelu (np. http://100.70.120.9:11434/v1/chat/completions)")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.gen:
        if not OR_KEY: print("BRAK OPENROUTER_API_KEY / ~/.openrouter_key"); sys.exit(1)
        cmd_gen(a.per)
    elif a.eval:
        cmd_eval(a.eval, api=a.api, label=a.label, out=a.out)
    else:
        ap.print_help()
