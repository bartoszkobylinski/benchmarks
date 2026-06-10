#!/usr/bin/env python3
"""Pipeline jakości polskiego tekstu (warstwowy, obiektywny przed LLM).

    input text
      -> normalizacja unicode / whitespace
      -> LanguageTool (lokalny serwer lub publiczne API)
      -> spellchecker fallback / słownik domenowy
      -> reguły własne (anty-myślnik, anty-anglicyzm, anty-watowanie)
      -> LLM judge/rewrite (opcjonalnie, hook)
      -> diff + confidence + suggestions

Cel: twardy, nie-LLM sygnał poprawności PL plus konkretne sugestie poprawek.
Używany do oceny/filtrowania danych treningowych (to nie benchmark).

Usage:
  python3 bench/pl_quality.py --text "Zrobiłem research i dam ci feedback— szybko."
  python3 bench/pl_quality.py slayer-data/style/style_pl_sft_v1.jsonl --limit 50 --json out.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, asdict

PUBLIC_API = "https://api.languagetool.org/v2/check"

# --- słownik domenowy: terminy/nazwy, których spellchecker NIE ma traktować jako błąd
DOMAIN_DICT = {
    "qlora", "lora", "tokenizer", "openrouter", "deepseek", "qwen", "bielik", "pllum",
    "api", "url", "jsonl", "sft", "dpo", "gpu", "llm", "rag", "saas", "crm", "kpi",
    "online", "e-mail", "e-maila", "e-mailu", "deadline'u",
}

# --- anglicyzmy / kalki częste w "AI-polskim" -> sugerowany naturalny odpowiednik
ANGLICISMS = {
    "feedback": "informacja zwrotna",
    "feedbacku": "informacji zwrotnej",
    "deadline": "termin",
    "deadline'u": "terminu",
    "update": "aktualizacja",
    "update'u": "aktualizacji",
    "meeting": "spotkanie",
    "case": "przypadek",
    "feature": "funkcja",
    "insight": "wniosek",
    "insighty": "wnioski",
    "research": "badanie",
    "target": "cel",
    "dedykowany": "przeznaczony",
    "dedykowana": "przeznaczona",
    "asap": "jak najszybciej",
    "fyi": "dla informacji",
}
# kalki frazowe (regex -> sugestia)
CALQUES = [
    (r"opcj\w* na stole", "dostępne opcje"),
    (r"na koniec dnia", "ostatecznie"),
    (r"robi\w* sens", "ma sens / mieć sens"),
    (r"adres\w+ problem\w*", "zająć się problemem"),
    (r"w temacie\b", "w sprawie"),
]
# watowanie asystenckie (do wycięcia)
HEDGING = [
    r"z (?:wielką )?chęcią", r"oczywiście[,!]? oto", r"mam nadzieję,? że (?:to )?pomoże",
    r"śmiało (?:pytaj|pisz)", r"jasne!?\s", r"już (?:tłumaczę|wyjaśniam)",
    r"jako (?:model|asystent|si|ai)\b",
]


@dataclass
class Finding:
    stage: str
    kind: str
    message: str
    span: str = ""
    suggestion: str = ""


@dataclass
class Report:
    text: str
    normalized: str
    findings: list = field(default_factory=list)
    confidence: float = 1.0
    suggestions: list = field(default_factory=list)
    diff: list = field(default_factory=list)  # (original_fragment, suggested_fragment)
    lt_available: bool = True


# --------- Stage 1: normalizacja ---------
def normalize(text: str) -> tuple[str, list]:
    findings = []
    norm = unicodedata.normalize("NFC", text)
    if any(unicodedata.category(c) == "Cf" for c in norm):  # invisible format chars
        norm = "".join(c for c in norm if unicodedata.category(c) != "Cf")
        findings.append(Finding("normalize", "unicode", "usunięto niewidoczne znaki formatujące"))
    nb = norm.replace(" ", " ")
    if nb != norm:
        findings.append(Finding("normalize", "whitespace", "twarda spacja -> zwykła"))
        norm = nb
    fixed = re.sub(r"[ \t]+", " ", norm)
    fixed = re.sub(r" +([,.;:!?])", r"\1", fixed)
    fixed = re.sub(r"\n{3,}", "\n\n", fixed).strip()
    if fixed != norm:
        findings.append(Finding("normalize", "whitespace", "znormalizowano spacje/interpunkcję"))
    return fixed, findings


# --------- Stage 2: LanguageTool ---------
class LanguageTool:
    def __init__(self, url: str | None = None, sleep: float = 0.0):
        self.sleep = sleep
        self.tool = None
        self.url = url or PUBLIC_API
        self.mode = "api"
        if url is None:
            try:  # spróbuj lokalnego serwera przez wrapper (bez limitów)
                import language_tool_python  # type: ignore
                self.tool = language_tool_python.LanguageTool("pl-PL")
                self.mode = "local"
            except Exception:
                self.tool = None

    def check(self, text: str) -> list[dict]:
        if self.tool is not None:
            return [{
                "message": m.message,
                "rule": {"id": m.rule_id, "category": {"id": m.category}},
                "context": {"text": m.context},
                "replacements": [{"value": r} for r in (m.replacements or [])[:3]],
                "offset": m.offset, "length": m.error_length,
            } for m in self.tool.check(text)]
        # publiczne API
        data = urllib.parse.urlencode({"text": text, "language": "pl-PL"}).encode()
        req = urllib.request.Request(self.url, data=data, headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json", "User-Agent": "slayer-pl-quality/1.0"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    out = json.loads(resp.read()).get("matches", [])
                if self.sleep:
                    time.sleep(self.sleep)
                return out
            except Exception:
                if attempt == 3:
                    return []
                time.sleep(5 + 5 * attempt)
        return []


IGNORE_LT = {"WHITESPACE_RULE"}


def lt_category(m: dict) -> str:
    rid = (m.get("rule", {}).get("id", "") or "").upper()
    cat = (m.get("rule", {}).get("category", {}).get("id", "") or "").upper()
    # działa i dla public API (TYPOS/PUNCTUATION/STYLE), i dla lokalnego LT (polskie id)
    if rid.startswith("MORFOLOGIK") or "TYPO" in cat or "LITEROWK" in cat:
        return "ortografia"
    if "PUNCT" in cat or "INTERPUNKC" in cat or "TYPOGRAPH" in cat:
        return "interpunkcja"
    if "STYL" in cat or "REDUNDAN" in cat or "PLAIN_ENGLISH" in cat:
        return "styl"
    return "gramatyka"


# --------- Stage 3: spellcheck fallback / słownik domenowy ---------
def placeholder_spans(text: str) -> list:
    return [(m.start(), m.end()) for m in re.finditer(r"\[[^\]]{1,40}\]", text)]


def spell_filter(matches: list, text: str) -> list:
    """Zdejmij ortograficzne false-positives: słownik domenowy i placeholdery [..]."""
    holes = placeholder_spans(text)
    kept = []
    for m in matches:
        if lt_category(m) == "ortografia":
            off = m.get("offset", 0)
            frag = text[off: off + m.get("length", 0)].lower()
            if frag in DOMAIN_DICT:
                continue
            if any(a <= off < b for a, b in holes):  # wewnątrz [Imię i Nazwisko]
                continue
        kept.append(m)
    return kept


# --------- Stage 4: reguły własne ---------
def custom_rules(text: str) -> list:
    out = []
    inline = re.sub(r"(?m)^\s*[—–-]\s+", "", text)
    n_dash = len(re.findall(r"[—–]", inline)) + len(re.findall(r"\s-\s", inline))
    if n_dash >= 2:
        out.append(Finding("custom", "myślniki", f"nadużycie myślników inline ({n_dash})",
                           suggestion="zamień na przecinki/kropki"))
    low = text.lower()
    for w, repl in ANGLICISMS.items():
        if re.search(rf"\b{re.escape(w)}\b", low):
            out.append(Finding("custom", "anglicyzm", f"„{w}” -> „{repl}”", span=w, suggestion=repl))
    for pat, repl in CALQUES:
        if re.search(pat, low):
            out.append(Finding("custom", "kalka", f"kalka -> „{repl}”", suggestion=repl))
    for pat in HEDGING:
        m = re.search(pat, low)
        if m:
            out.append(Finding("custom", "watowanie", f"asystenckie watowanie: „{m.group(0)}”",
                               suggestion="usuń"))
    if re.search(r"\b[A-ZĄĆĘŁŃÓŚŹŻ]{4,}\b", text):
        out.append(Finding("custom", "caps", "słowo KAPSEM (krzyk)"))
    if re.search(r"\*\*|__|^#{1,6}\s|^\s*[*-]\s", text, re.M):
        out.append(Finding("custom", "markdown", "markdown w odpowiedzi (gwiazdki/nagłówki/listy)",
                           suggestion="czysty tekst zamiast markdownu"))
    ph = re.findall(r"\[[^\]]{1,40}\]", text)
    if ph:
        out.append(Finding("custom", "placeholder", f"placeholdery: {', '.join(ph[:3])}",
                           suggestion="wstaw konkret albo pomiń"))
    return out


# --------- Aggregate ---------
def assess(text: str, lt: LanguageTool | None = None, run_lt: bool = True) -> Report:
    norm, nfind = normalize(text)
    rep = Report(text=text, normalized=norm, findings=list(nfind))
    rep.lt_available = bool(lt and lt.tool) if lt else False

    if run_lt and lt is not None:
        matches = spell_filter([m for m in lt.check(norm)
                                if m.get("rule", {}).get("id") not in IGNORE_LT], norm)
        for m in matches:
            repls = [r["value"] for r in m.get("replacements", [])][:3]
            rep.findings.append(Finding("languagetool", lt_category(m),
                                        m.get("message", "")[:120],
                                        span=m.get("context", {}).get("text", "")[:60],
                                        suggestion=", ".join(repls)))

    rep.findings.extend(custom_rules(norm))

    # confidence: kary za błędy, znormalizowane do długości
    wc = max(1, len(re.findall(r"\w+", norm)))
    pen = 0.0
    weights = {"ortografia": 0.12, "gramatyka": 0.15, "interpunkcja": 0.06, "styl": 0.05,
               "anglicyzm": 0.12, "kalka": 0.10, "myślniki": 0.10, "watowanie": 0.08,
               "caps": 0.04, "unicode": 0.03, "whitespace": 0.01}
    for f in rep.findings:
        pen += weights.get(f.kind, 0.05)
    pen = pen / (1 + wc / 60)  # dłuższy tekst -> łagodniej za pojedynczy błąd
    rep.confidence = round(max(0.0, 1.0 - pen), 3)
    rep.suggestions = [f"[{f.kind}] {f.message}" + (f" => {f.suggestion}" if f.suggestion else "")
                       for f in rep.findings if f.suggestion or f.kind not in ("whitespace", "unicode")]
    if norm != text:
        rep.diff.append((text, norm))
    return rep


def qa(rec: dict) -> tuple[str, str]:
    m = rec.get("messages", [])
    q = next((x["content"] for x in m if x["role"] == "user"), "")
    a = next((x["content"] for x in m if x["role"] == "assistant"), "")
    return q, a


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", help="JSONL z polami messages (pomijane gdy --text)")
    ap.add_argument("--text", default="", help="pojedynczy tekst do oceny")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--verified-only", action="store_true")
    ap.add_argument("--url", default="", help="zdalny serwer LT v2/check; puste = lokalny wrapper lub publiczne API")
    ap.add_argument("--sleep", type=float, default=3.0, help="przerwa dla publicznego API")
    ap.add_argument("--no-lt", action="store_true", help="pomiń LanguageTool (tylko reguły własne)")
    ap.add_argument("--json", default="", help="zapisz raporty per rekord do JSONL")
    args = ap.parse_args()

    lt = None if args.no_lt else LanguageTool(url=args.url or None, sleep=args.sleep)
    if lt:
        print(f"LanguageTool tryb: {lt.mode}", flush=True)

    if args.text:
        rep = assess(args.text, lt, run_lt=not args.no_lt)
        print(json.dumps(asdict(rep), ensure_ascii=False, indent=2, default=lambda o: o.__dict__))
        return 0

    if not args.path:
        raise SystemExit("podaj plik JSONL albo --text")
    recs = [json.loads(l) for l in open(args.path, encoding="utf-8") if l.strip()]
    if args.verified_only:
        recs = [r for r in recs if r.get("verified")]
    recs = recs[:args.limit]

    jf = open(args.json, "w", encoding="utf-8") if args.json else None
    conf_sum = 0.0
    clean = 0
    kind_counts = {}
    worst = []
    for i, r in enumerate(recs):
        q, a = qa(r)
        rep = assess(a, lt, run_lt=not args.no_lt)
        conf_sum += rep.confidence
        real = [f for f in rep.findings if f.kind not in ("whitespace", "unicode")]
        if not real:
            clean += 1
        for f in real:
            kind_counts[f.kind] = kind_counts.get(f.kind, 0) + 1
        worst.append((rep.confidence, q, a, real))
        if jf:
            jf.write(json.dumps({"q": q, "a": a, "report": asdict(rep)},
                                ensure_ascii=False, default=lambda o: o.__dict__) + "\n")
        print(f"  [{i+1}/{len(recs)}] confidence={rep.confidence}  błędów={len(real)}", flush=True)
    if jf:
        jf.close()

    n = len(recs)
    print(f"\n=== PODSUMOWANIE ({n} rekordów) ===")
    print(f"czystych (0 realnych uwag): {clean} ({100*clean/n:.1f}%)")
    print(f"średni confidence: {conf_sum/n:.3f}")
    print("\n-- typy uwag --")
    for k, c in sorted(kind_counts.items(), key=lambda x: -x[1]):
        print(f"  {k:14s} {c}")
    worst.sort()
    print("\n-- najsłabsze przykłady --")
    for conf, q, a, real in worst[:6]:
        print(f"\n  conf={conf}  {q[:70]}")
        print(f"  A: {a[:150]}")
        for f in real[:4]:
            print(f"     • [{f.stage}/{f.kind}] {f.message}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
