# Belebele PL / EN

## Co mierzy
Czytanie ze zrozumieniem (reading comprehension) na krótkich pasażach. Wersja `pol_Latn`
mierzy rozumienie PL, wersja `eng_Latn` służy jako regresja EN. Para PL/EN na tym samym
formacie pozwala odróżnić problem językowy od problemu kompetencji.

## Dataset
- `facebook/belebele`, configi `pol_Latn` i `eng_Latn`, po 900 itemów, MCQ A-D
- Licencja CC-BY-SA, brak train splitu (z natury eval-only)

## Metryka i protokół
- Metryka decyzyjna: **accuracy** (generacja litery, exact match); w gate'ach v2 także tryb likelihood
- Standard: pełne 900 itemów, seed 42

## Skrypt
```bash
python3 scripts/bench_mcq.py belebele      # PL
python3 scripts/bench_mcq.py belebele_en   # EN regresja
```

## Train policy
`eval_only`. Ważne: to jedyne zadanie z zestawu KLEJ-owego gate'u bez train splitu,
przez co służy jako kanarek kontaminacji (patrz niżej).

## Wyniki referencyjne
n=900, seed 42 (snapshot 2026-06):

- PL: Qwen3.5-9B 89.4, Bielik-11B-v3 86.3
- EN: Qwen3.5-9B 94.9, Bielik-11B-v3 92.4

## Znane pułapki / debug
- **Rola kanarka:** w v2 wszystkie zadania z train splitami urosły, a Belebele +0 pp.
  Tak wykryliśmy, że "win" v2 na KLEJ to artefakt trenowania na train splitach, nie realny
  wzrost kompetencji. Jeśli po treningu rosną tylko zadania trenowane, a Belebele stoi,
  to nie jest poprawa modelu.
- Benchmark dość nasycony (~90%); małe delty są w szumie próbkowania.

## Decyzja treningowa
Słabe Belebele PL przy dobrym EN: SFT na rozumieniu tekstu PL (własne syntetyki, nie itemy).
Spadek EN po tuningu: replay EN.
