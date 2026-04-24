# Codebase Review — Team Meeting Notes

Prepared by Ravi. Covers the full pipeline end to end.
Format: observations, open questions, things to consciously confirm or change.

---

## 0. Where Do the Questions Go? (Numbers Audit)


This is the most important thing to verify before trusting any of the training data.

Starting point (from README, after parse filters):
  849,781 questions  (score >= 0, has LaTeX, >= 50 chars of plain text)
  1,294,372 answers

Final output:
  Train: 228,179 triplets
  Val:    28,522 triplets
  Test:   28,523 triplets
  Total: 285,224 triplets

That means 849,781 - 285,224 = 564,557 questions (66.43%) are dropped in build_triplets.py.

Here are the filtering steps in code order and where each loss occurs:

Step 1 — Operation label filter (build_triplets.py line 389):
  questions["operation"].notna() — only 48.75% get a label
  Kept:   414,229
  Dropped: 435,552   <-- single largest loss, more than half the data

Step 2 — No answer available (skipped_no_answer):
  Questions with no answers in the parsed answers parquet.
  Observed: 81,993.

Step 3 — Empty anchor or positive text (skipped_empty_anchor, skipped_empty_positive):
  Edge cases. Expected to be small.

Step 4 — No recognized topic tag (dataset["topic"].notna()):
  Questions whose first SE tag is not in TOPIC_NORMALIZATION dict.
  Exact count is not directly emitted in triplets_report.json, but this is one source of the
  remaining drop between "with_operation_label" and "final_dataset_questions".

Step 5 — Single-operation topics (valid_topics filter, line 470):
  Topics where only one operation type appears are dropped entirely.
  Observed: 0 dropped. Logic: `dataset.groupby("topic")["anchor_op"].nunique() >= 2`

Step 6 — No valid negative during triplet building (skipped_no_negative):
  Questions that can't be paired with a different-operation answer in the same topic+split.
  Observed: 0 in train/val/test.

Net of steps 2-6: 414,229 - 285,224 = 129,005 questions lost.

The breakdown above is from data/processed/triplets_report.json produced by
SLURM job 6715576 (completed 2026-03-30).

Verified from triplets_report.json:
  - "skipped.no_answer_for_question"
  - "skipped.dropped_single_op_topics"
  - "questions.with_operation_label" = 414,229 (48.75%)
  - The topic distribution looks reasonable (calculus should dominate)
  - The operation distribution looks reasonable (no single operation > 50%)
  - Summation in particular — see section 2 below.

---

## 1. Data Parsing (parse_arqmath.py)

### Self-evident
- Score >= 0 keeps neutral and positively-received posts. Intentionally inclusive.
- LaTeX required for both questions and answers.
- Min 50 chars plain text: reasonable floor.
- parse_body() uses BeautifulSoup. Important: soup.get_text() extracts ALL text INCLUDING
  the raw LaTeX strings inside math-container spans. So plain_text ALREADY contains
  the LaTeX expressions inline (e.g. "find the derivative of \frac{d}{dx}(x^2)").
  The `latex` field is just those same strings collected separately as a pipe-joined string.
  This means the model sees raw LaTeX in training text — correct and intentional,
  but not stated anywhere in the code comments.

### Open questions
- Score = 0 threshold: a score of 0 means nobody voted, or upvotes/downvotes cancelled.
  Worth checking the score distribution after data lands — could we tighten to > 0?
  Minimal code change.
- LaTeX required on ANSWERS too: some quality answers to math questions are in prose
  ("By the dominated convergence theorem, the integral is..."). These are filtered out.
  Is that okay? Keeps the data distribution consistent but may bias toward answer styles
  that heavily use symbolic notation.
- double-counting in operation_input: operation_input = Title + plain_text + latex.
  Since plain_text already contains the raw LaTeX strings (via get_text()), every
  LaTeX expression is counted twice in the operation scorer. Doesn't change the argmax
  result but worth confirming this is intentional.

---

## 2. Triplet Construction (build_triplets.py)

The teammate who wrote this file made many decisions. This section is where most of the
team discussion should happen.

### What is clearly good
- Split at the question level before building triplets. No question or its answer
  appears in more than one split.
- Negatives sampled within-split. No test-set answers appear in training negatives.
- Stratified by topic x operation to reduce skew.
- Questions in topics with fewer than 2 distinct operations are dropped (can't form
  valid operation-different negatives). This is logged.

### Topic normalization — questions for the team

get_primary_topic() takes the FIRST tag in the question's tag list that it recognizes.
Tag order is user-supplied on Math SE with no enforced priority.

1. "sequences-and-series" maps to discrete_math.
   This is likely wrong. Taylor series, power series, radius of convergence, and
   convergence tests (ratio test, integral test) are calculus/analysis topics.
   The majority of sequences-and-series questions on Math SE are about continuous math,
   not combinatorics. Suggest moving to analysis or creating a separate category.

2. Tag ordering matters and is arbitrary.
   A question tagged "probability|linear-algebra" gets topic=probability.
   A question tagged "linear-algebra|probability" gets topic=linear_algebra.
   Same question, different outcome. We can't fix this without semantic tagging,
   but the team should know about it when interpreting topic-level results.

3. Many common tags are missing from the dict. Any question whose first recognized
   tag is not in the dict gets topic=None and is silently dropped. Notable gaps:
   - trigonometry
   - vector-spaces (linear algebra variant)
   - group-theory (abstract algebra variant)
   - graph-theory (discrete math)
   - logic, set-theory, fourier-analysis, metric-spaces
   This is a scope decision, not a bug. The team should agree on what's in/out.

4. "statistics" maps to probability.
   Statistics (regression, hypothesis testing, confidence intervals) and probability
   theory (distributions, expected value) are different subfields. Is merging them
   too coarse for hard negative construction? A statistics answer and a probability
   answer could both match a calculus anchor equally poorly.

### Operation labeling — most sensitive area

label_operation() counts regex matches across 6 patterns and takes the argmax.
Ties are broken by a fixed priority list: differentiation > integration > limit >
summation > matrix > probability.

Potential false positives and confounds:

1. \bsum\b in summation patterns (line 148):
   "sum" is one of the most common words in all of mathematics. "The sum of the angles,"
   "find the sum of this series," "in summary" — all match. This almost certainly
   inflates summation counts substantially. VERIFY this in the operation distribution
   in triplets_report.json. If summation is > 30% of labeled questions something is off.

2. \bseries\b in summation (line 148):
   "power series" and "Fourier series" involve integration and limits, not just summation.
   "The series converges" is often a limit question. Over-broad.

3. \\partial always signals differentiation:
   \partial appears in PDEs, in boundary notation (\partial\Omega for boundary of a domain),
   and in multivariable integrals. Not cleanly differentiation-only.

4. \btrace\b in matrix (line 163):
   "trace" is a general English word. In math context should mostly be fine but
   "tracing the curve" or "tracing the argument" would match.

5. Tie-breaking priority is arbitrary and asymmetric:
   Differentiation is first in the priority list. Any question that equally discusses
   differentiation and integration (common in Fundamental Theorem of Calculus problems)
   always gets labeled differentiation. This could systematically over-represent
   differentiation in the labeled set.

6. Labels are on questions, not answers:
   The negative answer's operation label is inherited from its source question.
   If the answer says "we first integrate both sides then differentiate" it is still
   labeled with whatever operation its question was labeled. The answer content is
   not independently verified to match the operation label.

### One negative per anchor - do we wanna increase?

Each question produces exactly one triplet with one randomly sampled negative.
The negative operation is randomly chosen from available operation types (within topic,
within split). An alternative is to produce one triplet per available operation — for a
differentiation question in calculus with integration/limit/summation negatives available,
that would be 3 triplets instead of 1. This would triple the dataset at no annotation cost.

Is the single-negative design intentional?

---

## 3. Training (mamba_finetune.py)

These are our decisions. Documenting for team awareness.

Temperature = 0.07:
  Industry standard (from CLIP). Produces sharp contrastive distributions.
  Not ablated. Reasonable starting point.

Learning rate = 2e-5:
  Standard fine-tuning LR. Not ablated.

Effective batch = 64 (16 per GPU x 4 gradient accumulation):
  On the low side for contrastive learning. SimCSE (a standard sentence embedding paper)
  uses 512. With batch=64, each anchor sees 63 soft negatives + 64 hard negatives.
  More negatives generally = better InfoNCE signal. If memory allows at the 130M scale,
  try batch=32, grad_accum=4 (effective=128) or batch=16, grad_accum=8 (effective=128).

Epochs = 3:
  Reasonable. Best checkpoint saved by val loss. May stop improving before 3 epochs
  if the dataset is large relative to model capacity.

Max length = 512 tokens:
  For last_token pooling: the last real token is the last token of a potentially
  truncated document. If an answer's conclusion ("therefore the derivative is 2x")
  falls beyond 512 tokens, it is cut. This somewhat undermines the professor's point
  about final statements having high weight, so we might want to check if we want to increase this.

No zero-shot baseline:
  We don't evaluate the base (pre-fine-tuning) Mamba-2 checkpoint on the test set.
  This is easy to add and would let us report "improvement from fine-tuning = X points."
  Recommend doing this.

---

## 4. Evaluation (mamba_eval.py)

What we have:
- Pairwise accuracy: sim(anchor, positive) > sim(anchor, negative). Binary ranking.
- Margin: mean and median of (sim_pos - sim_neg).
- Latency: tokens/sec per batch, for the Mamba speed analysis.

Gaps:

1. Binary ranking is a weak proxy for real retrieval.
   With one positive and one randomly-sampled hard negative per anchor, pairwise
   accuracy measures whether the model ranks the correct answer above a single negative.
   Real retrieval pools contain thousands of candidates. A model scoring 85% pairwise
   accuracy could still fail badly when ranking against a full candidate pool.
   We should note this as a limitation in the paper.

2. Test negatives are not the hardest.
   The negatives in the test set were sampled randomly (from same topic, different
   operation). They are not the hardest negatives the model will face in deployment.
   Results likely overestimate real-world performance, and we should be clear about this.
   Consistent across all four models, so comparisons are still valid.

5. Latency tracking only in Mamba eval.
   The professor explicitly asked for latency vs sequence length. For the comparison
   to be meaningful, RoBERTa and DeBERTa need the same tracking.
   Action item: Anooshka/Aishwarya to add latency logging.

6. Phase 2 diagnostic (operation clustering) not yet written.
   Deliberately deferred — will be designed once we have retrieval results and can see
   which operations are confused. The embeddings.npz output was removed for now;
   we may want to re-add it once we decide what Phase 2 looks like.

---

## 5. Cross-Cutting Observations

1. plain_text contains LaTeX inline (see section 1). Not obvious. Document this.

2. Tokenization confound:
   At the same 512-token limit, Mamba-2 sees more characters than RoBERTa
   (21% more efficient tokenization = more input content per forward pass).
   This slightly favors Mamba in terms of information available. Mention as a
   limitation in the write-up.

3. Anchor text is Title + plain_text only:
   No ablation on whether just the Title alone would be better for retrieval.
   The title is what a user types when searching. Could be worth a sentence in the
   paper even if not a full experiment.

4. Accepted answer vs best-score answer:
   When an accepted answer exists we use it as the positive; otherwise we use the
   highest-scoring answer. The split between these two sources is logged in
   triplets_report.json ("positive_source_distribution"). Worth checking — if the
   majority of positives are best-score (not accepted), the quality assumption changes.

5. build_triplets.py came from a teammate:
   The operation labeling logic and topic normalization were written collaboratively.
   Both files together should be reviewed as a team, especially TOPIC_NORMALIZATION
   and OPERATION_PATTERNS. The decisions in those two dicts have the largest effect
   on what the model actually trains on.


7. Review the missing tags in TOPIC_NORMALIZATION — agree on what topics are in scope.
