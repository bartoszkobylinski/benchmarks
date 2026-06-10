#!/usr/bin/env python3
"""Obiektywny check poprawności polskiego przez LanguageTool (niezależny od LLM).

LanguageTool ma tysiące reguł PL: gramatyka, ortografia, interpunkcja, styl.
To twardy, nie-LLM sygnał jakości danych treningowych. Domyślnie używa publicznego
API (bez instalacji); dla skali można odpalić lokalny serwer LT i podać --url.

Kategorie raportujemy osobno: ORTOGRAFIA (literówki) vs GRAMATYKA/INTERPUNKCJA/STYL.

Usage:
  python3 bench/grammar_check.py slayer-data/style/style_pl_sft_v1.jsonl --limit 25
  python3 bench/grammar_check.py FILE --verified-only --sleep 3.5
  # lokalny serwer LT (bez limitów):  --url http://localhost:8081/v2/check --sleep 0
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter

API = "https://api.languagetool.org/v2/check"
# Reguły czysto typograficzne/whitespace, które nie świadczą o błędnym polskim.
IGNORE_RULES = {"WHITESPACE_RULE", "WORD_REPEAT_RULE"}
SPELL_CATS = {"TYPOS", "MORFOLOGIK_RULE_PL_PL"}


def qa(rec: dict) -> tuple[str, str]:
    m = rec.get("messages", [])
    q = next((x["content"] for x in m if x["role"] == "user"), "")
    a = next((x["content"] for x in m if x["role"] == "assistant"), "")
    return q, a


def words(text: str) -> int:
    return len(re.findall(r"[A-Za-ząćęłńóśźżĄĆĘŁŃÓŚŹŻ]+", text))


def check(text: str, url: str) -> list[dict]:
    data = urllib.parse.urlencode({
        "text": text, "language": "pl-PL",
        "enabledOnly": "false", "level": "default",
    }).encode()
    req = urllib.request.Request(url, data=data, headers={
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
        "User-Agent": "slayer-grammar-check/1.0",
    })
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read()).get("matches", [])
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5 + 5 * attempt)
    return []


def classify(match: dict) -> str:
    rule = match.get("rule", {})
    cat = rule.get("category", {}).get("id", "")
    rid = rule.get("id", "")
    if cat in SPELL_CATS or rid.startswith("MORFOLOGIK"):
        return "ortografia"
    if cat in ("PUNCTUATION", "TYPOGRAPHY"):
        return "interpunkcja"
    if cat in ("STYLE", "REDUNDANCY", "PLAIN_ENGLISH"):
        return "styl"
    return "gramatyka"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--limit", type=int, default=25, help="ile rekordów sprawdzić (limit API)")
    ap.add_argument("--verified-only", action="store_true")
    ap.add_argument("--sleep", type=float, default=3.5, help="przerwa między zapytaniami (limit API)")
    ap.add_argument("--url", default=API)
    ap.add_argument("--show", type=int, default=8, help="ile przykładów błędów pokazać")
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.path, encoding="utf-8") if l.strip()]
    if args.verified_only:
        recs = [r for r in recs if r.get("verified")]
    recs = recs[:args.limit]
    if not recs:
        raise SystemExit("brak rekordów do sprawdzenia")

    cat_counts = Counter()
    rule_counts = Counter()
    total_words = 0
    clean = 0
    flagged = []  # (n_errs, q, a, matches)
    print(f"LanguageTool ({args.url}) na {len(recs)} rekordach…\n", flush=True)
    for i, r in enumerate(recs):
        q, a = qa(r)
        try:
            matches = [m for m in check(a, args.url) if m.get("rule", {}).get("id") not in IGNORE_RULES]
        except Exception as e:  # noqa: BLE001
            print(f"  [warn] rec {i}: {e}", flush=True)
            matches = []
        total_words += words(a)
        if not matches:
            clean += 1
        else:
            flagged.append((len(matches), q, a, matches))
        for m in matches:
            cat_counts[classify(m)] += 1
            rule_counts[m.get("rule", {}).get("id", "?")] += 1
        print(f"  [{i+1}/{len(recs)}] błędów: {len(matches)}", flush=True)
        if args.sleep:
            time.sleep(args.sleep)

    n = len(recs)
    errs = sum(cat_counts.values())
    print(f"\n=== WYNIK LanguageTool ===")
    print(f"rekordów: {n}   bez błędów: {clean} ({100*clean/n:.1f}%)   błędów łącznie: {errs}")
    print(f"błędy / 100 słów: {100*errs/total_words:.2f}" if total_words else "")
    print("\n-- wg kategorii --")
    for c, k in cat_counts.most_common():
        print(f"  {c:14s} {k}")
    print("\n-- najczęstsze reguły --")
    for rule, k in rule_counts.most_common(10):
        print(f"  {k:3d}  {rule}")

    flagged.sort(reverse=True)
    print(f"\n-- przykłady (najwięcej błędów) --")
    for n_err, q, a, matches in flagged[:args.show]:
        print(f"\n  ({n_err} błędów) {q[:70]}")
        print(f"  A: {a[:160]}")
        for m in matches[:4]:
            ctx = m.get("context", {}).get("text", "")
            msg = m.get("message", "")
            print(f"     • [{classify(m)}] {msg[:90]}  «{ctx[:50]}»")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
