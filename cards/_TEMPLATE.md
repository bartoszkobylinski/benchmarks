# <Nazwa benchmarku>

## Co mierzy
Jedna-dwie linie: jaką kompetencję modelu testuje i po co nam ten sygnał.

## Dataset
- Źródło (HF id / URL), split, licencja
- Rozmiar, język

## Metryka i protokół
- Metryka decyzyjna (jedna!) + metryki pomocnicze
- Tryb: likelihood / generacja+exact-match / generacja+exec / sędzia LLM
- Domyślne n, seed, decoding

## Skrypt
`scripts/<plik>` + przykładowe wywołanie.

## Train policy
`eval_only` / `decon_only` / `train_allowed` (które splity wolno trenować).

## Wyniki referencyjne
Snapshot z datą: model → wynik. Aktualne JSON-y w results/ głównego repo.

## Znane pułapki / debug
Co już nas ugryzło przy tym benchu i jak to rozpoznać.

## Decyzja treningowa
Co oznacza słaby wynik: jaki dataset / metoda treningu z tego wynika.
