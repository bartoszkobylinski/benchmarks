# Competency → Benchmark map (v2 regression gates)

Every gate runs **three-way: base Qwen3.5-27B / slayer (base+adapter) / Bielik-11B-v3** — fixed n + seed,
**aggregates only** (bench-purity), eval-only (never trained), contamination-checked vs the replay mix.
Primary readout = **Δ slayer vs base** (forgetting signal); Bielik = external baseline for context.
Note: saturated/contaminated benches (e.g. HumanEval) are valid only for the *relative* Δ, not absolute scores.

**Eval method legend:** `LL` = answer log-likelihood MCQ (reuse `bench/bench_llmzszl_likelihood.py --adapter`) ·
`GEN+EM` = generation + exact-match · `GEN+EXEC` = generation + code execution (pass@1) ·
`VERIF` = verifiable constraints · `JUDGE` = open LLM judge (Qwen3.5-122B) · `LT` = LanguageTool.

---

## A. Target axes — Polish (want ↑; this is the point of the model)

### A0. KLEJ task suite — the v2 "crush" targets (train on TRAIN split, eval on TEST only)
All scored at **matched temperature** across models (greedy / temp 0, or answer-likelihood) — the
shipped board's Bielik@0.2-vs-Qwen@0.7 mismatch is invalid for a fair Δ. `train→` = trainable.

| task | Benchmark | HF dataset | Method | Train split? | v1 vs best-Bielik |
|---|---|---|---|---|---|
| `polish_psc` | Polish Summaries Corpus (semantic sim) | `allegro/klej-psc` | LL/GEN | ✅ train→ | −5.38 (top priority) |
| `polish_ppc` | Polish Paraphrase Corpus | `sdadas/ppc` | LL/GEN | ✅ train→ | −3.50 |
| `polemo2_in` | PolEmo2.0-IN (sentiment) | `allegro/klej` (polemo2-in) | LL | ✅ train→ | −1.25 |
| `polish_8tags` | 8Tags (topic clf) | `sdadas/8tags` | LL | ✅ train→ (cap/class) | −1.07 |
| `polish_dyk` | DYK / Czy wiesz? (QA correctness) | `allegro/klej-dyk` | LL | ✅ train→ | −0.29 |
| `polish_belebele` | Belebele-pl (reading comp) | `facebook/belebele` (pol_Latn) | LL | ❌ eval-only | +4.34 (recover −1.22 vs base) |

### A1. Other PL targets (style is still primary — don't let task-SFT flatten it)
| Competency | Benchmark | HF dataset | Method | Metric |
|---|---|---|---|---|
| PL style / naturalness | own eval | `eval_style.py` (held-out) | JUDGE | naturalness 1–5, win-rate vs base |
| PL anti-AI-tells | own | `make_anglicyzm_report.py`, `make_translationese_report.py` | rules | dash/anglicism/markdown rate ↓ |
| PL grammar/orthography | LanguageTool | `pl_quality.py` / `grammar_check.py` | LT | errors / 1k words ↓ |
| PL knowledge/reasoning | **LLMzSzŁ** | `amu-cai/llmzszl-dataset` | LL | accuracy (n=400) |
| PL reading comprehension | PoQuAD | `clarin-pl/poquad` | GEN+EM | EM/F1 |

## B. Core retention gates — run EVERY checkpoint (cheap, covers the critique)
| Competency | Benchmark | HF dataset | Method | n |
|---|---|---|---|---|
| EN knowledge / multitask | **MMLU** | `cais/mmlu` | LL | ~400 |
| Reasoning (hard MCQ) | **ARC-Challenge** | `allenai/ai2_arc` | LL | ~300 |
| Commonsense | **HellaSwag** | `Rowan/hellaswag` | LL | ~400 |
| Coreference/commonsense | WinoGrande | `allenai/winogrande` | LL | ~300 |
| Math (grade-school) | **GSM8K** | `openai/gsm8k` (test) | GEN+EM | ~200 |
| Code (real signal) | **LiveCodeBench-lite** (contam-free) + **EvalPlus** (HumanEval+/MBPP+) | `livecodebench/code_generation_lite`, `evalplus/humanevalplus`, `evalplus/mbppplus` | GEN+EXEC | ~150 |
| Code (legacy sanity) | HumanEval — *defunct/saturated*, relative-Δ only | `openai/openai_humaneval` | GEN+EXEC | 164 |
| Instruction following | **IFEval** | `google/IFEval` | VERIF | ~200 |
| Truthfulness/factuality | TruthfulQA | `truthfulqa/truthful_qa` (MC) | LL | ~200 |
| Multilingual reasoning | **MGSM** (de/es/fr + pl-proxy) | `juletxara/mgsm` | GEN+EM | ~200 |
| Safety / over-refusal | XSTest | `walledai/XSTest` | JUDGE | ~250 |

→ Core ≈ 10 axes, mostly cheap LL; the readout is a **one-page Δ table**. This is the defensive minimum.

## C. Extended — final report / periodic (heavier; don't run every checkpoint)
| Competency | Benchmark | HF dataset | Method |
|---|---|---|---|
| Hard math | MATH | `hendrycks/competition_math` | GEN+EM |
| Code (realistic/library) | BigCodeBench + LiveCodeBench (full) | `bigcode/bigcodebench`, `livecodebench/code_generation` | GEN+EXEC |
| Broad multilingual knowledge | MMMLU | `openai/MMMLU` | LL |
| Translation quality | FLORES-200 | `openlanguagedata/flores_plus` | COMET/chrF |
| Holistic helpfulness | MT-Bench / AlpacaEval2 | `lmsys/mt_bench…` / `tatsu-lab/alpaca_eval` | JUDGE |
| Long context | RULER (subset) | gen | retrieval acc |

---

## Pass criterion
**PL target axes ↑** AND **every core retention axis Δ ≥ −0.5 pp** (no meaningful drop).
Report Δ vs base AND vs Bielik, broken down by axis (style/grammar/reasoning/factuality/coding/
multilingual/safety) — never a single cherry-picked number.

## Build order (cheapest signal first)
1. LL harness already exists (`bench_llmzszl_likelihood.py`) → add MMLU/ARC/HellaSwag/WinoGrande/
   TruthfulQA/Belebele/PolEmo2 as configs (same scoring). One script, many datasets.
2. `GEN+EM` runner for GSM8K/MGSM/PoQuAD/MATH (generate, parse final answer).
3. `GEN+EXEC` runner for HumanEval/MBPP (sandboxed exec, pass@1).
4. `VERIF` for IFEval; `JUDGE` (open Qwen3.5-122B) for style/safety/helpfulness.
