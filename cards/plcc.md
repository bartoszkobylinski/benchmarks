# PLCC (zewnętrzny) — Polish Linguistic and Cultural Competency

## Co mierzy
Zewnętrzny benchmark sdadasa (OPI): wiedza i kompetencja kulturowo-językowa PL. 600 ręcznie
napisanych pytań, 6 kategorii: history, geography, culture & tradition, art & entertainment,
grammar, vocab. ~Połowa zamknięte (single/multiple choice, matching, filtering), reszta krótkie
odpowiedzi otwarte z konkretnym faktem. NIE mierzy generatywnej natywności (kalki, AI-tells,
fleksja w użyciu) — od tego jest nasz `polnative.md`.

## Dataset
- Paper: arXiv:2503.00995; leaderboard + pytania: `hf.co/spaces/sdadas/plcc` (plik `data.json`
  zawiera pytania i wyniki wszystkich modeli — publiczne).
- UWAGA kolizja nazw: nasz wewnętrzny bench nazywał się PLCC przez jeden dzień (2026-06-13),
  przemianowany na PolNative.

## Metryka i protokół
- Accuracy per kategoria + średnia z 6 kategorii.
- Cudzy harness (leaderboard); nasz ewentualny lokalny run wymagałby własnego harnessu na
  pytaniach z `data.json`.

## Skrypt
Brak własnego (na razie czytamy leaderboard). Pytania publiczne → możliwy lokalny run slayera.

## Train policy
`eval_only` + DECON: pytania są publiczne w sieci, więc (1) nie wolno ich trenować świadomie,
(2) przy korpusach CPT z crawla sprawdzać dedup vs `data.json` (pytania mogły wyciec do crawli).

## Wyniki referencyjne
Snapshot leaderboardu 2026-06-13 (avg z 6 kategorii):
| model | avg | grammar | vocab | culture&trad |
|---|---|---|---|---|
| gemini-3.1-pro-preview | 97.0 | — | — | — |
| claude-fable-5 | 95.0 | — | — | — |
| qwen3.7-max | 86.83 | 83 | 83 | 86 |
| **Bielik-11B-v3.0-Instruct** | **70.67** | 57 | 67 | 78 |
| Qwen3.5-122B-A10B (nasz sędzia) | 68.33 | 73 | 61 | 62 |
| Qwen3.6-35B-A3B | 55.0 | 67 | 44 | 44 |
| **Qwen3.5-27B (nasza baza)** | **54.33** | 62 | 54 | 46 |
| Qwen3.5-9B | 40.33 | 54 | 38 | 36 |

## Znane pułapki / debug
- Struktura przewagi Bielika v3 nad bazą (+16.3): kultura (78 vs 46) i vocab (67 vs 54);
  w grammar Bielik PRZEGRYWA z Qwenami (57 vs 62-73). Wniosek: gap to wiedza, nie gramatyka.
- Sędzia naszego PolNative (Qwen3.5-122B) ma tu 68.33 — poniżej Bielika v3; pamiętać przy
  interpretacji werdyktów judge w domenach wiedzowych.

## Decyzja treningowa
Cel dla slayer-v3+: zamknąć gap 54.33 → ≥70 głównie przez CPT wiedzy (kultura/historia/realia),
nie przez gramatykę (tę baza już ma lepszą od Bielika). Komplementarny do PolNative:
PLCC = co model WIE, PolNative = jak NATYWNIE pisze.
