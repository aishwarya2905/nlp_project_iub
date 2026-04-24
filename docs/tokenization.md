# Tokenization Analysis

Compares how RoBERTa, DeBERTa-v3, and Mamba-2 tokenize LaTeX-heavy mathematical text.

Runs as part of the data pipeline:
```bash
sbatch bash_scripts/data_processing.sh   # tokenization_check.py runs as step 4
```

Or standalone:
```bash
python src/tokenization_check.py
```

---

## Dataset

LaTeX expressions extracted from ARQMath-3:

- Questions: 3,837,960 expressions
- Answers: 6,606,586 expressions
- Total unique (after deduplication): 7,930,794
- Random sample used for evaluation: 500 expressions

---

## Key Findings

| Metric | RoBERTa | DeBERTa-v3 | Mamba-2 |
|---|---|---|---|
| Mean token/character ratio | 0.7257 | 0.7710 | 0.5669 |
| Relative to RoBERTa (mean) | — | 1.06× | 0.78× |
| Relative to RoBERTa (median) | — | 1.07× | 0.78× |

Efficiency ranking for math text: **Mamba-2 > RoBERTa > DeBERTa-v3**

- **Mamba-2** is the most token-efficient — ~22% fewer tokens per character than RoBERTa. Its GPT-NeoX tokenizer handles LaTeX notation compactly.
- **DeBERTa-v3** is the least efficient — ~6–7% more tokens than RoBERTa. Its SentencePiece tokenizer fragments LaTeX symbols more aggressively.
- Lower token/char ratio = higher compression = more content fits in 512 tokens.

---

## Relevance to Experimental Design

At the same 512-token limit, Mamba-2 encodes ~21% more characters of mathematical content than RoBERTa. This is a tokenization confound: Mamba-2 sees more input per step, which could partially explain any performance advantage independent of architecture. Report as a limitation.

DeBERTa-v3's higher token count means longer sequences, higher memory usage, and slower training on LaTeX-heavy data — a structural disadvantage despite its stronger contextual representations.

---

## Top 10 Most Divergent Expressions

Expressions with the largest token count differences (by highest Mamba/RoBERTa ratio):

| RoBERTa Tokens | DeBERTa-v3 Tokens | Mamba Tokens | Mamba/RoBERTa |
|---|---|---|---|
| 130 | 122 | 128 | 0.98× |
| 54  | 58  | 52  | 0.96× |
| 75  | 88  | 72  | 0.96× |
| 72  | 77  | 69  | 0.96× |
| 46  | 51  | 44  | 0.96× |
| 37  | 38  | 35  | 0.95× |
| 88  | 91  | 83  | 0.94× |
| 51  | 53  | 48  | 0.94× |
| 34  | 35  | 32  | 0.94× |
| 31  | 31  | 29  | 0.94× |
