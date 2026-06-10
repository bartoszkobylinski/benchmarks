# FLORES-200 PL↔EN

## Co mierzy
Jakość tłumaczenia w obie strony (PL→EN i EN→PL). Pośrednio: kompetencję dwujęzyczną
i naturalność polszczyzny generowanej z angielskiego źródła.

## Dataset
- `openlanguagedata/flores_plus`, split devtest, pary `pol_Latn` / `eng_Latn`
- Dataset gated na HF: wymaga `HF_TOKEN` w env

## Metryka i protokół
- Metryka decyzyjna: **chrF** (sacrebleu); odporniejsza na bogatą morfologię polskiego niż BLEU
- Pomocniczo: BLEU
- Standard: N=300 zdań per kierunek, seed 42; raport osobno per kierunek

## Skrypt
```bash
HF_TOKEN=... python3 scripts/bench_flores.py 300 42
```

## Train policy
`eval_only` (devtest). Inne splity FLORES jako dane treningowe: tylko z deduplikacją vs devtest.

## Wyniki referencyjne
Snapshot 2026-06: w leaderboardzie (n=600 łącznie) Qwen3.5-9B wygrywa z Bielikiem.
Liczby chrF per kierunek w `results/` głównego repo.

## Znane pułapki / debug
- BLEU na polskim systematycznie zaniża modele piszące naturalnie (fleksja); dlatego chrF.
- Czytać kierunki OSOBNO: EN→PL testuje generację polszczyzny, PL→EN rozumienie polskiego.
  Asymetria delty po tuningu mówi, co się zmieniło.
- Modele potrafią dodawać meta-komentarze ("Oto tłumaczenie:"); parsing je ucina, ale
  wzrost takich przypadków po tuningu to regresja instruction following, nie tłumaczenia.

## Decyzja treningowa
Słabe FLORES: SFT tłumaczeniowy tylko, jeśli tłumaczenie jest produktowym priorytetem.
Spadek EN→PL po style-SFT: sprawdzić, czy styl nie nadpisuje wierności (overfit na rejestr).
