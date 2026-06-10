# PES (Państwowy Egzamin Specjalizacyjny)

## Co mierzy
Ekspercką wiedzę medyczną po polsku (egzaminy specjalizacyjne lekarzy, ~60 specjalizacji).
Sygnał głębokiej wiedzy domenowej PL; długi ogon, którego nie pokrywa MMLU.

## Dataset
- Zbiór pytań PES, MCQ A-E, ~70k itemów, podział per specjalizacja

## Metryka i protokół
- Metryka decyzyjna: **accuracy** (generacja litery, exact match)
- Agregaty per specjalizacja (tylko COUNTS, bez itemów)
- Standard: pełny zbiór albo stała próbka, seed 42

## Skrypt
```bash
python3 scripts/bench_mcq.py pes [N] [seed]
```
Backend: ollama (modele GGUF lokalnie).

## Train policy
`eval_only`.

## Wyniki referencyjne
Pełne n=70010, seed 42 (snapshot 2026-06): Qwen3.5-9B **52.7**, Bielik-11B-v3 48.0.
Najlepsze kategorie Bielika: medycyna rodzinna 67.6, psychiatria dziecięca 62.5;
najsłabsze: chirurgia szczękowo-twarzowa 31.6.

## Znane pułapki / debug
- Pytania PES bywają z różnych lat; nie zakładać stabilności trudności między latami.
- Duży zbiór: pełny przebieg jest drogi, do iteracji używać stałej próbki z tym samym seedem.
- Wiedza medyczna to nie cel Slayera; czytamy PES głównie jako regresję wiedzy domenowej PL.

## Decyzja treningowa
Słaby PES sam w sobie nie uzasadnia treningu medycznego. Spadek po tuningu = sygnał
zapominania wiedzy PL (zmniejszyć wagę stylu/zadań, dodać replay wiedzy).
