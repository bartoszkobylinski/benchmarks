# HumanEval (kod, gate GEN+EXEC)

## Co mierzy
Retencję umiejętności kodowania po tuningu. Benchmark jest nasycony i skontaminowany
w pretrainingu wszystkich nowoczesnych baz, więc **liczy się wyłącznie Δ slayer vs base**,
nigdy absolutny wynik.

## Dataset
- `openai/openai_humaneval` (164 zadania), pobierany z repo openai/human-eval

## Metryka i protokół
- Metryka decyzyjna: **pass@1**, generacja greedy, wykonanie testów w subprocesie z timeoutem
- UWAGA: wykonuje kod wygenerowany przez model; odpalać na maszynie, której nie żal

## Skrypt
```bash
python3 scripts/humaneval_hf.py --model Qwen/Qwen3.5-27B [--adapter <ckpt>]
```

## Train policy
`eval_only` (i tak jest skontaminowany; dlatego tylko Δ).

## Wyniki referencyjne
Baseline'y w `results/humaneval_*.json` i `results/CODE_BENCH.md` głównego repo.
Docelowo wymiana na LiveCodeBench-lite + EvalPlus (contamination-free, patrz docs/GATES.md C).

## Znane pułapki / debug
- Spadek pass@1 po style-SFT to często regresja FORMATU (model przestaje zwracać czysty
  blok ```python, dodaje gadanie po polsku), nie umiejętności. Sprawdzić odpowiedzi
  niesparsowane przed wnioskiem.
- 164 zadania = ziarnisty wynik (1 zadanie ≈ 0.6 pp); delty < 2 pp ostrożnie.
- Timeout per task: wolna maszyna potrafi zaniżyć wynik; trzymać stały sprzęt dla porównań.

## Decyzja treningowa
Δ < −2 pp vs base: dodać replay kodu do miksu albo zmniejszyć agresywność style-SFT.
