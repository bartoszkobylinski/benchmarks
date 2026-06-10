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
Gate v2 (27B + adapter, n=200/task, seed 42): rdzeń macro 87.8 (psc 97.5, ppc 81.0, dyk 86.0,
belebele 92.0, 8tags 81.0, polemo2 89.5); rozszerzenie macro 74.6.

**Te liczby są skażone treningiem na train splitach; patrz niżej.**

## Znane pułapki / debug
- **Lekcja v2 (najważniejsza):** "win" v2 na KLEJ był artefaktem train splitów. Dowód
  w agregatach: belebele (bez train splitu) +0 pp, psc (z train splitem) +26.5 pp.
  Wyników v2-vs-Bielik nie publikujemy. Linia v3 = wyłącznie held-out, claim 5-shot.
- **Mismatch temperatur unieważnia porównanie.** Historyczny baseline (screenshot z
  leaderboardu) miał Bielika @0.2 i Qwena @0.7; deterministyczna klasyfikacja faworyzuje
  niską temperaturę. Re-baseline przy matched decoding przed jakimkolwiek claimem.
- Macro average maskuje regresje pojedynczych zadań; zawsze czytać per-task.
- Zmiana sformułowania promptu = nowy baseline (zadania klasyfikacyjne są prompt-sensitive).

## Decyzja treningowa
Open PL słabe przy mocnych MCQ/EN: SFT na zadaniach w stylu Open PL z train splitów.
Nie trenować chat-heavy SFT pod ten wynik (to nie jest benchmark czatu).
