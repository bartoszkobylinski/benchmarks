# LLMzSzŁ (LLM-y w Szkole Łomżyńskiej)

## Co mierzy
Wiedzę i rozumowanie po polsku na prawdziwych polskich egzaminach państwowych
(ósmoklasisty, gimnazjalne, maturalne, zawodowe). Główny benchmark wiedzy PL projektu;
to na nim Bielik historycznie wygrywał z bazowym Qwenem, więc to nasz podstawowy cel.

## Dataset
- `amu-cai/llmzszl-dataset` (HF), pełny zbiór ~18.8k pytań MCQ A-D
- Kategorie: Egzaminy Zawodowe / Maturalne / Gimnazjalne / Ósmoklasisty

## Metryka i protokół
Metryka decyzyjna: **accuracy**. Dwa tryby, świadomie rozdzielone:

1. **Likelihood** (`bench_llmzszl_likelihood.py`): model skoruje każdą opcję jako kontynuację
   promptu, wygrywa najwyższy średni log-likelihood. To tryb zgodny z paperem LLMzSzŁ
   i lm-eval-harness. Standard porównań: `--n 400 --seed 42`. Wspiera sharding na Vast
   (`--num-shards/--shard-index`, scalanie: `merge_llmzszl_likelihood_shards.py`).
2. **Generacja litery** (`bench_llmzszl_generate.py`, `bench_mcq.py llmzszl`): model generuje
   odpowiedź, parsujemy literę, exact match. Ten sam zbiór i sampling co tryb likelihood
   (apples-to-apples między trybami co do itemów, ale NIE co do metryki).

## Skrypt
```bash
python3 scripts/bench_llmzszl_likelihood.py --model Qwen/Qwen3.5-27B [--adapter <ckpt>] --n 400 --seed 42
python3 scripts/bench_llmzszl_generate.py --model Qwen/Qwen3.5-27B --n 400 --seed 42
```

## Train policy
`eval_only`. Wolno analizować wyłącznie agregaty (kategoria/rok/typ egzaminu, rozkład liter,
cechy tekstowe typu liczby/jednostki). Zakaz pisania przykładów treningowych na bazie itemów.

## Wyniki referencyjne
Likelihood, n=400, seed 42 (snapshot 2026-06):

- slayer v1 (27B + adapter): **65.0**
- Qwen3.5-27B base: 58.5
- Bielik-11B-v3: 56.0
- Qwen3.5-9B: 50.7

Generacja litery, pełne n=18821 (ollama, Q4): Bielik 61.1, Qwen3.5-9B 58.2
(średnia z 4 seedów: 60.5 vs 57.9). Uwaga: w trybie generatywnym Bielik wygrywa,
w likelihood przegrywa z 27B; to nie sprzeczność, to różne metryki.

## Znane pułapki / debug
- **Nie mieszać trybów.** Wynik likelihood ≠ wynik generatywny; porównania tylko w obrębie trybu.
- Tryb generatywny ma pole `unparsed` (Bielik: 23 itemy na pełnym zbiorze); wzrost unparsed
  po tuningu to zwykle regresja formatu odpowiedzi, nie wiedzy.
- Benchmark jest prompt-sensitive; zmiana promptu = nowy baseline dla wszystkich modeli.
- Trudne podgrupy z papera i naszych agregatów: odpowiedzi numeryczne, jednostki, egzaminy zawodowe.

## Decyzja treningowa
Słabość w kategoriach liczbowych/jednostkowych/zawodowych: syntetyczne rodziny zadań MCQ
z weryfikowalną odpowiedzią + GRPO/RLVR, nie kopiowanie pytań. Ogólna słabość PL przy dobrych
wynikach EN: raczej SFT wiedzy PL / CPT decyzja przez pełną diagnozę, nie ten bench solo.
