# Regresja EN: MMLU, ARC-Challenge, GSM8K (+ Belebele EN)

## Co mierzy
Czy tuning polski nie zepsuł kompetencji bazowych: wiedza EN (MMLU), trudne rozumowanie
MCQ (ARC), matematyka (GSM8K), czytanie EN (Belebele EN). Czytamy wyłącznie **Δ vs base**;
absolutne wyniki nie są celem projektu.

## Dataset
- `cais/mmlu` (n~2000 w leaderboardzie, ~400 w gate'ach)
- `allenai/ai2_arc` ARC-Challenge (n=1172 / ~300)
- `openai/gsm8k` test (n=600 / ~200)
- `facebook/belebele` eng_Latn (n=900), karta: [belebele.md](belebele.md)

## Metryka i protokół
- MCQ: accuracy (generacja litery przez `bench_mcq.py`; w gate'ach v2 tryb likelihood)
- GSM8K: exact match na finalnej liczbie całkowitej w formacie `#### <int>`
- Stały n + seed (42); idempotentne

## Skrypt
```bash
python3 scripts/bench_mcq.py mmlu 2000 42
python3 scripts/bench_mcq.py arc 0 42
python3 scripts/bench_gsm8k.py 600 42
```

## Train policy
`eval_only`.

## Wyniki referencyjne
Snapshot 2026-06 (ollama, seed 42): 

| bench | Qwen3.5-9B | Bielik-11B-v3 |
|---|---|---|
| MMLU (n=2000) | 77.1 | 67.2 |
| ARC (n=1172) | 94.1 | 89.2 |
| GSM8K (n=600) | 90.5 | 56.0 |
| Belebele EN (n=900) | 94.9 | 92.4 |

Baza 27B ma własne baseline'y w `results/gate_base*.json`.

## Znane pułapki / debug
- GSM8K: spadek bywa regresją FORMATU (model przestaje kończyć `#### int`), nie matematyki.
  Sprawdzić rate odpowiedzi niesparsowanych zanim ogłosi się utratę rozumowania.
- ARC/MMLU blisko sufitu dla 27B; delty < ~1 pp są w szumie próbkowania.
- Kryterium gate'u: każda oś retencji Δ ≥ −0.5 pp vs base (patrz docs/GATES.md).

## Decyzja treningowa
Regresja EN po tuningu PL: zmniejszyć wagę zadań polskich albo dodać replay EN do miksu.
