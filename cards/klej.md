# KLEJ (10 zadań) / gate Open-PL

## Co mierzy
Klasyczne zadania NLP po polsku: klasyfikacja sentymentu, parafrazy, NER, podobieństwo
semantyczne, cyberbullying, oceny recenzji. To miara kompetencji NLP, NIE jakości czatu.

## Dataset
Rdzeń (gate v2): `allegro/klej-psc`, `sdadas/ppc`, `allegro/klej` (polemo2-in),
`sdadas/8tags`, `allegro/klej-dyk`, `facebook/belebele` (pol_Latn).
Rozszerzenie: NKJP-NER, CDSC-E, CDSC-R, CBD, Allegro Reviews.

## Metryka i protokół
- Metryka decyzyjna: **macro accuracy**, ale decyzje podejmujemy per-task (średnia maskuje regresje)
- CDSC-R: Spearman; Allegro Reviews: accuracy + MAE
- Generacja + parse labela, greedy/deterministycznie, ta sama temperatura dla wszystkich modeli
- Prompty IDENTYCZNE z formatem treningowym (`build_klej_sft.py`); konsystencja train/eval
- Standard: n=200-300 per task, seed 42, test split

## Skrypt
```bash
python3 scripts/klej_eval.py [--adapter <ckpt>] --n 300 --seed 42 --tasks all
```

## Train policy
**Train splity: train_allowed. Test splity: eval_only.** Każdy raportowany wynik musi mieć
flagę, czy train split zadania był w miksie treningowym. Wyniki na zadaniach trenowanych
NIE liczą się do publicznych claimów.

## Wyniki referencyjne

Baseline Open-PL-style, 6 zadań, snapshot 2026-06-09 (`results/klej_baseline_v1.json`).
UWAGA: Bielik @temp 0.2, Qwen @temp 0.7, NIE matched; deterministyczna klasyfikacja
faworyzuje niską temperaturę, więc liczby Qwena/slayera są zapewne zaniżone.

| zadanie (n) | Bielik-7B @0.2 | Bielik-11B @0.2 | Qwen-27B base @0.7 | slayer v1 @0.7 |
|---|---|---|---|---|
| polish_psc (1078) | **91.93** | 83.77 | 85.25 | 86.55 |
| polish_ppc (1000) | **76.10** | 73.60 | 70.50 | 72.60 |
| polish_dyk (1029) | 79.01 | **89.31** | 87.07 | 89.02 |
| polish_belebele (900) | 88.11 | 88.33 | **93.89** | 92.67 |
| polish_8tags (4372) | **79.32** | 79.16 | 77.70 | 78.25 |
| polemo2_in (722) | 76.45 | **79.92** | 77.42 | 78.67 |
| PL AVG | 81.82 | 82.35 | 81.97 | **82.96** |

Odczyt: slayer v1 (adapter stylu, NIE trenowany na tych zadaniach) wygrywa średnią, ale
per-task przegrywa z najlepszym Bielikiem na psc (−5.38), ppc (−3.50), 8tags (−1.07); to są
cele treningowe v2 z docs/GATES.md A0. Belebele: slayer 92.67 vs base 93.89 (−1.22 do odzyskania).
Poprzeczką per task jest BEST-Bielik (7B wygrywa z 11B na psc/ppc/8tags!), nie sam 11B.

Gate v2 (27B + adapter v2, n=200/task, seed 42, własny harness `klej_eval.py`, nieporównywalny
z tabelą wyżej): rdzeń macro 87.8 (psc 97.5, ppc 81.0, dyk 86.0, belebele 92.0, 8tags 81.0,
polemo2 89.5); rozszerzenie macro 74.6. **Te liczby są skażone treningiem na train splitach;
patrz niżej.**

## Znane pułapki / debug
- **Lekcja v2 (najważniejsza):** "win" v2 na KLEJ był artefaktem train splitów. Dowód
  w agregatach: belebele (bez train splitu) +0 pp, psc (z train splitem) +26.5 pp.
  Wyników v2-vs-Bielik nie publikujemy. Linia v3 = wyłącznie held-out, claim 5-shot.
- **Mismatch temperatur unieważnia porównanie.** Baseline wyżej ma Bielika @0.2 i Qwena @0.7;
  deterministyczna klasyfikacja faworyzuje niską temperaturę. Re-baseline przy matched
  decoding przed jakimkolwiek claimem.
- **Bielik-7B bije Bielika-11B** na psc/ppc/8tags. Porównujemy się do best-Bielik per task,
  inaczej zaniżamy poprzeczkę.
- **Dwa harnessy, dwie skale.** Liczby z Open-PL-style baseline'u i z `klej_eval.py` (inne
  prompty, inny sampling) NIE są porównywalne między sobą; delty liczyć tylko w obrębie
  jednego harnessu.
- Macro average maskuje regresje pojedynczych zadań; zawsze czytać per-task.
- Zmiana sformułowania promptu = nowy baseline (zadania klasyfikacyjne są prompt-sensitive).

## Decyzja treningowa
Open PL słabe przy mocnych MCQ/EN: SFT na zadaniach w stylu Open PL z train splitów.
Nie trenować chat-heavy SFT pod ten wynik (to nie jest benchmark czatu).
