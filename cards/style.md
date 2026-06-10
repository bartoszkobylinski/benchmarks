# Styl PL (własny eval stylu i naturalności)

## Co mierzy
Naturalność polszczyzny i brak AI-telli: nadużywanie myślników/półpauz, anglicyzmy,
translationese, watowanie, markdown tam gdzie nie trzeba. To główna oś produktu slayer-style;
benchmarki zadaniowe tego nie widzą.

## Dataset
Własny held-out zestaw promptów (nie wchodzi do SFT). Generacje base vs base+adapter
na identycznych promptach i parametrach.

## Metryka i protokół
Warstwowo, od twardych metryk do sędziego:

1. **Reguły** (`pl_quality.py`, raporty anglicyzmów/translationese): liczba myślników na
   1k słów, rate anglicyzmów, markdown rate. Obiektywne, nie-LLM.
2. **LanguageTool** (`pl_quality.py`, `grammar_check.py`): błędy gramatyczne/ortograficzne na 1k słów.
3. **Sędzia LLM** (`rejudge_style_openjudge.py`): naturalność 1-5 i win-rate tuned vs base,
   porównanie parami w obu kolejnościach (debias pozycji).

Metryka decyzyjna: **win-rate vs base** + brak regresji w metrykach twardych.

## Skrypt
```bash
# na podzie: generacje
ADAPTER=<ckpt> python3 scripts/eval_style.py holdout_v1.jsonl out_tuned.jsonl
python3 scripts/eval_style.py holdout_v1.jsonl out_base.jsonl
# lokalnie: metryki twarde + sędzia
python3 scripts/pl_quality.py ...
python3 scripts/rejudge_style_openjudge.py ...
```

## Train policy
Prompty held-out: `eval_only`. Dane style-SFT kurowane osobno (jakość > ilość, ~1000-1500
świetnych przykładów bije 3k+).

## Wyniki referencyjne
Linia slayer-style-qwen3.5-27b: szczegóły w `TRAINING_LOG.md` i model card w głównym repo.

## Znane pułapki / debug
- **Sędzia musi być otwarty** (polityka: Qwen3.5-122B/397B, Apache-2.0). Opus tylko do
  walidacji metodologii, nigdy jako filtr danych ani sędzia wyników publikowanych.
- Sędzia LLM lubi nagradzać dłuższe odpowiedzi; kontrolować długość albo raportować ją obok.
- Position bias: zawsze oceniać pary w obu kolejnościach.
- Styl potrafi rosnąć kosztem wiedzy; każdy eval stylu biegnie w parze z próbką regresji
  wiedzy (LLMzSzŁ n=400 + EN gates).
- Metryki twarde najpierw: jeśli dash-rate spadł a sędzia nie widzi różnicy, to sędzia
  jest nieczuły, nie model zły.

## Decyzja treningowa
Słaby styl przy dobrej wiedzy: kuracja danych style-SFT (LIMA-style), nie zwiększanie wolumenu.
Regresja wiedzy po style-SFT: mniejszy LR / mniej epok / replay.
