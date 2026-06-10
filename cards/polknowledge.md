# PolKnowledge (własny bench wiedzy o Polsce)

## Co mierzy
Długi ogon wiedzy o Polsce, którego NIE mierzy Open PL Leaderboard: regionalia, prawo,
idiomy, kultura, współczesność. Funkcja: (1) wymiarowanie CPT (ile wiedzy brakuje i gdzie),
(2) held-out asset do re-evalu po CPT.

## Dataset
Własny, generowany dwuetapowo z niezależną weryfikacją:
- teacher (deepseek-v4-pro) generuje pytania + gold
- NIEZALEŻNY otwarty weryfikator (gpt-oss-120b) potwierdza poprawność; tylko zweryfikowane
  pytania wchodzą do benchu
- Domeny: geografia, historia, idiomy, kultura, nauka, prawo, regionalia, współczesność (~150 pytań)

## Metryka i protokół
- Metryka decyzyjna: **accuracy per domena** (weryfikator ocenia trafność odpowiedzi vs gold)
- Pytania otwarte (nie MCQ), krótka odpowiedź

## Skrypt
```bash
OPENROUTER_API_KEY=... python3 scripts/polknowledge.py --gen --per 8   # budowa benchu
python3 scripts/polknowledge.py --eval "<model>"                        # ewaluacja
```

## Train policy
`eval_only`, held-out. Dedup vs atomy treningowe (`runs/test_atoms.txt`). Bench nie wchodzi
do treningu pod żadną postacią; inaczej traci sens jako miara CPT.

## Wyniki referencyjne
Snapshot 2026-06: Bielik-11B-v3 overall **85.1** (regionalia najsłabsze: 61.1).
Qwen3.5-9B: plik `pk_qwen9b.json` pokazuje 0.0, ale to artefakt harnessu (puste odpowiedzi
modelu, prawdopodobnie thinking mode / template), NIE realny wynik. Do powtórzenia.

## Znane pułapki / debug
- **Wynik 0.0 = bug, nie wiedza.** Najpierw sprawdzić pole `ans` w detail: puste stringi
  oznaczają problem z generacją/template, nie z wiedzą modelu.
- Teacher i weryfikator muszą być od siebie niezależne (inna rodzina modeli); inaczej
  weryfikacja przepuszcza błędy teachera.
- Provenance: teacher deepseek (MIT), weryfikator otwarte wagi; Opus tylko do walidacji
  procesu, nigdy jako filtr/źródło danych.
- Mały n per domena (~20): czytać delty ostrożnie, szum jest duży.

## Decyzja treningowa
Niska accuracy w konkretnych domenach wymiaruje CPT: które domeny wymagają korpusu.
Regionalia to typowo najsłabsza domena nawet u Bielika; dobry cel dla korpusu lokalnego.
