# Benchmark tasks - Slayer v1

Cel: zamienić istniejący leaderboard w wiarygodny system decyzyjny dla treningu.
Benchmarki mówią, czy robić SFT, CPT, GRPO, albo nic.

## B0 - Current state

Live:

- public page: `https://slayer.fabryka.ai/leaderboard`
- local data: `results/leaderboard.json`

Current local result:

- Bielik wins: `LLMzSzL`
- Qwen3.5-9B wins: `PES`, `Belebele PL`, `PoQuAD`, `FLORES`, `Belebele EN`, `ARC`, `MMLU`, `GSM8K`
- LLMzSzL likelihood smoke (`n=400`, seed 42):
  - Qwen3.5-27B: `58.5`
  - Bielik-11B-v3: `56.0`
  - Qwen3.5-9B: `50.7`

Important caveat:

- current MCQ harness asks the model to generate a letter
- official LLMzSzL paper uses LM Evaluation Harness style answer likelihood
- these are not the same metric

## B1 - Make benchmark taxonomy explicit

### B1.1 Split benchmarks by what they measure

Owner: eval

Output:

- `results/benchmark_taxonomy.json`

Required groups:

- `open_pl_nlp`: Polemo2, KLEJ-NER, DYK, PolQA, PoQuAD if official Open PL configs are available
- `exam_mcq`: LLMzSzL, PES, Belebele
- `grounded_qa`: PoQuAD judged, PoQuAD exact/F1
- `translation`: FLORES PL<->EN
- `english_regression`: ARC, MMLU, GSM8K, Belebele EN
- `chat_quality`: Polish MT-Bench or private judge set, not Open PL

Acceptance:

- each benchmark has metric, split, sample size, license/source, training-use policy
- field `train_policy` is one of `eval_only`, `decon_only`, `train_allowed`

## B2 - Official-vs-current harness parity

### B2.1 LLMzSzL official harness mode

Owner: eval

Why:

The LLMzSzL paper uses an MMLU-like likelihood setup in lm-eval-harness:
the model scores answer options and the highest likelihood answer wins. Our
current `bench_mcq.py` asks for a generated letter. Both are useful, but they
measure different behavior.

Output:

- `bench/bench_llmzszl_likelihood.py` or lm-eval task config
- `results/llmzszl_likelihood_baseline.json`

Acceptance:

- same dataset: `amu-cai/llmzszl-dataset`
- same prompt shape as paper:
  - exam question
  - answer options A-D
  - "Prawidlowa odpowiedz:" / equivalent
- reports accuracy by exam type/domain/year if fields exist
- compares against current generative-letter score

### B2.2 MCQ prompt sensitivity

Owner: eval

Output:

- `results/mcq_prompt_sensitivity.json`

Run variants:

- current `letter only`
- answer likelihood
- answer text generation
- Polish system prompt vs no system prompt
- option-order shuffle sanity check

Acceptance:

- if ranking changes across modes, mark benchmark as prompt-sensitive
- do not use prompt-sensitive gains as training victory without explanation

## B3 - Add Qwen3.5-27B diagnosis

### B3.1 Extend model list

Owner: infra/eval

Current:

- Bielik-11B-v3
- Qwen3.5-9B

Add:

- Qwen3.5-27B
- optionally Qwen3.5-35B-A3B

Output:

- `results/leaderboard_qwen27.json`

Acceptance:

- same benchmark sample, same seed, same backend notes
- Qwen 27B gets full Polish + English regression suite before any training

Decision:

- current decision: use `Qwen/Qwen3.5-27B` as final base
- keep `Qwen/Qwen3.5-9B` only for cheap iteration/smoke tests
- if 9B is close enough, keep 9B for cheap iteration and validate final on 27B

## B4 - Open PL leaderboard parity

### B4.1 Official Open PL task runner

Owner: eval

Benchmarks:

- Polemo2
- KLEJ-NER
- DYK
- PolQA
- PoQuAD

Output:

- `results/open_pl_official_baseline.json`

Acceptance:

- uses official configs where possible
- 5-shot if leaderboard uses 5-shot
- reports per-task score, not just average
- stores config revision/hash

Important:

- these are mostly NLP/classification/extractive QA tasks, not chat
- do not train chat-heavy SFT to optimize this score

## B5 - Error analysis without leakage

### B5.1 Aggregate-only LLMzSzL analysis

Owner: eval

Inspired by LLMzSzL paper:

- numeric answers are hard
- calculation/unit questions are hard
- professional exams are hard
- answer-label bias can exist

Output:

- `results/llmzszl_error_aggregate.json`

Allowed:

- aggregate features
- category/domain/year scores
- option-label distribution
- text feature counts

Forbidden:

- inspecting individual benchmark items to write training examples
- copying benchmark questions into train data

Acceptance:

- features include numbers, units, keywords like `wynosi`, `koszt`, `oblicz`, `ha`, `mm`
- category gap Bielik vs Qwen shown
- recommendation maps to synthetic training task families, not copied examples

### B5.2 Benchmark contamination guard

Owner: data/eval

Output:

- `slayer-data/open-pl-heldout/`
- `results/decon_sources_manifest.json`

Acceptance:

- all benchmark/dev/test files used for evaluation are copied or referenced only as decon inputs
- quality pipeline includes them via `--decon-files`
- train artifacts list all decon files used

## B6 - Training decision matrix

### B6.1 Convert benchmark results into action

Owner: eval/training

Output:

- `results/training_decision.json`

Rules:

- if Open PL weak, but MCQ/English strong: SFT on Open PL-style tasks
- if LLMzSzL weak in numeric/unit/professional categories: verified synthetic MCQ + GRPO/RLVR verifier
- if PoQuAD weak on unanswerable: answerability SFT
- if FLORES weak: translation SFT only if important
- if English regression drops after tuning: reduce Polish task weight or add replay
- CPT only if perplexity and task baselines show broad Polish language weakness

Acceptance:

- each proposed training dataset links to a benchmark failure mode
- no dataset is justified by "more Polish data" alone

## Immediate next tasks

1. Run larger matched LLMzSzL likelihood comparison for Qwen3.5-27B vs Bielik (`n=4000`, same seed/mode).
2. Add Qwen3.5-27B to the broader existing suite: PES, PoQuAD, Belebele PL, FLORES, EN regression.
3. Add Open PL official task runner or wrapper for 5-shot Polemo2/KLEJ-NER/DYK/PolQA/PoQuAD.
4. Build aggregate-only LLMzSzL error report.
5. Keep CPT disabled unless PPL + task diagnosis show broad Polish weakness.

## Do not do

- Do not optimize all benchmarks with one dataset.
- Do not treat Open PL as chat quality.
- Do not treat current generated-letter MCQ score as identical to official lm-eval likelihood score.
- Do not use benchmark items as SFT seeds.
- Do not run CPT before benchmark diagnosis says it is needed.
