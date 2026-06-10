# PoQuAD

## Co mierzy
Ekstraktywne QA po polsku: odpowiedź wyłącznie na podstawie podanego fragmentu, w tym
umiejętność powiedzenia "Brak odpowiedzi w tekście" (answerability). Sygnał groundingu,
ważny dla RAG-owych zastosowań.

## Dataset
- `clarin-pl/poquad` (SQuAD 2.0-style, z pytaniami bez odpowiedzi)

## Metryka i protokół
- Metryka decyzyjna: **judged accuracy**: sędzia LLM ocenia semantyczną poprawność odpowiedzi
  (odporne na parafrazy, na które SQuAD-F1 jest ślepe)
- Pomocniczo: SQuAD-F1 i exact match jako podkategoria
- Dwie fazy: (1) inferencja modeli, (2) sędzia (ollama, `JUDGE_TAG`, domyślnie gemma2:27b)
- Standard: n=1000-1500, seed 42; abstain string dokładnie: `Brak odpowiedzi w tekście`

## Skrypt
```bash
JUDGE_TAG=gemma2:27b python3 scripts/bench_poquad.py 1000 42
```

## Train policy
`eval_only` dla test/dev splitu używanego w benchu. Train split PoQuAD: decyzja per linia
(jeśli trenowany, wynik oznaczamy jako trenowany i nie liczymy do claimów held-out).

## Wyniki referencyjne
Snapshot 2026-06: bench w leaderboardzie (n=1500), Qwen3.5-9B wygrywa z Bielikiem.
Aktualne liczby: `results/poquad-100.json` i leaderboard w głównym repo.

## Znane pułapki / debug
- **Sędzia to część metryki.** Zmiana modelu sędziego = nowy baseline; nigdy nie porównywać
  wyników ocenianych różnymi sędziami. Sędzia musi być otwartym modelem (polityka projektu).
- F1 potrafi karać poprawne parafrazy i nagradzać przekopiowane fragmenty; dlatego judged
  accuracy jest decyzyjne, a F1 tylko pomocnicze.
- Pytania unanswerable to osobny agregat; model może mieć dobre F1 i fatalny abstain rate.
- Odpowiedzi z `<think>` są czyszczone regexem przed oceną; sprawdzić, że nowy model nie
  wycieka thinking do odpowiedzi.

## Decyzja treningowa
Słabe unanswerable: answerability SFT (uczenie odmowy przy braku odpowiedzi w kontekście).
Słabe ogólnie przy dobrej wiedzy: SFT na grounded QA z własnych syntetyków.
