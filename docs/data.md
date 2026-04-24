# Data Pipeline

Source: **ARQMath-3** — Math Stack Exchange XML dump (`Posts.V1.3.xml`, ~2.47M posts)

Data and results are stored on [OneDrive](https://indiana-my.sharepoint.com/:f:/g/personal/anobajaj_iu_edu/IgD8rvyoOtzJQ7sxXv_ey8qVAcfxyNMMTpBysuiK1A94Txg?e=BYm6Dg).

---

## Pipeline

```
Posts.V1.3.xml
    parse_arqmath.py       filter + extract ->   arqmath_questions.parquet
                                                 arqmath_answers.parquet
    inspect_data.py        tag analysis     ->   results/tag_counts.json
    build_triplets.py      label + split    ->   triplets_train.jsonl
                                                 triplets_val.jsonl
                                                 triplets_test.jsonl
    tokenization_check.py  token stats      ->   results/tokenization_check.json
    build_diagnostic_set.py phase 2 sets    ->   data/processed/diagnostic_set.jsonl
                                                 data/processed/diagnostic_set_tight_synthetic.jsonl
```

To reproduce:
```bash
sbatch bash_scripts/data_processing.sh   # runs all 5 steps above in sequence
```

---

## Parsing (`src/parse_arqmath.py`)

Streams the XML and applies three filters:
- Score ≥ 0
- At least one LaTeX expression (from `<span class="math-container">`)
- Plain text ≥ 50 characters

Result: 849,781 questions and 1,294,372 answers kept (86.95% of total).

---

## Triplet Construction (`src/build_triplets.py`)

**Operation labeling**: Each question is labeled with its primary mathematical operation via regex match-counting on title + body + LaTeX. Seven operations: `differentiation`, `integration`, `limit`, `summation`, `matrix`, `statistics`, `probability`. Tie-breaking follows a fixed priority order: `differentiation > integration > limit > summation > matrix > statistics > probability`.

**Topic normalization**: Math SE tags are mapped to 9 canonical topics: `calculus`, `linear_algebra`, `probability`, `statistics`, `algebra`, `number_theory`, `analysis`, `geometry_topology`, `discrete_math` (mapping defined in `src/constants.py`). Questions with no matching tag are dropped.

**Triplet format**: anchor = question, positive = accepted (or best-scoring) answer, negative = answer from a different question in the **same topic but different operation**. Same-topic hard negatives force the model to distinguish operation structure, not just subject area.

**Splitting**: Done at the question level (no leakage). Stratified by `topic × operation`.

---

## Statistics

### Pipeline funnel (questions)

| Stage | Count | % of raw |
|---|---|---|
| Loaded from parquet | 849,781 | 100% |
| With operation label | 401,722 | 47.27% |
| After topic matching | 314,448 | 37.0% |
| - dropped: no answer | 80,328 | - |
| - dropped: accepted answer missing/mismatched | 2,842 | - |
| - dropped: no topic match | 6,946 | 1.73% |

### Splits (question-level, stratified by topic × operation)

| Split | Questions | Triplets |
|---|---|---|
| Train | 251,558 | 251,558 |
| Val | 31,445 | 31,445 |
| Test | 31,445 | 31,445 |

### Topic distribution (final dataset, 314,448 questions)

| Topic | Questions |
|---|---|
| calculus | 97,848 |
| analysis | 81,143 |
| linear_algebra | 45,284 |
| probability | 43,288 |
| geometry_topology | 12,820 |
| algebra | 12,222 |
| discrete_math | 12,091 |
| number_theory | 5,250 |
| statistics | 4,502 |

### Operation distribution (314,448 questions)

| Operation | Questions |
|---|---|
| integration | 73,325 |
| limit | 53,518 |
| matrix | 53,070 |
| summation | 47,834 |
| differentiation | 45,696 |
| probability | 38,606 |
| statistics | 2,399 |

---

## Tag Distribution Analysis (`src/inspect_data.py`)

Reads `arqmath_questions.parquet` and counts every Math SE tag across all questions. Output sorted by frequency saved to `results/tag_counts.json`.

**Purpose**: Used to decide which tags belong in `TOPIC_NORMALIZATION` in `constants.py`. Only tags with **≥ 1,000 occurrences** were considered; these were then mapped to one of the 9 canonical topics based on mathematical scope. Tags below threshold or without a clear topic fit are left unmapped and those questions are dropped.

```bash
python src/inspect_data.py
```

### Tag statistics

| | Count |
|---|---|
| Total unique tags in corpus | 1,797 |
| Tags with ≥ 1,000 occurrences | 266 |
| Tags mapped into `TOPIC_NORMALIZATION` | 230 |
| High-frequency tags excluded (no clear topic fit) | 36 |

Tags per canonical topic:

| Topic | Tags mapped |
|---|---|
| analysis | 56 |
| geometry_topology | 30 |
| algebra | 29 |
| discrete_math | 29 |
| calculus | 28 |
| number_theory | 20 |
| linear_algebra | 18 |
| probability | 17 |
| statistics | 3 |
