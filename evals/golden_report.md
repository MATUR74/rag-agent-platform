# Golden Set: retrieval and refusal quality

Questions: **160**; passed: **157/160**.
Expected document in top-5: **140/140**; answer keyword in those chunks: **140/140**; anywhere in candidates: **140/140**.
ACL leaks: **0**. Median retrieval+rerank: **12186.5 ms**; p95: **15526.6 ms**.

| Kind | Passed | Total |
|---|---|---|
| acl | 12 | 12 |
| fact | 119 | 120 |
| trap | 7 | 8 |
| unanswerable | 14 | 15 |
| version | 5 | 5 |

## Threshold

| Metric | Current | Recommended |
|---|---|---|
| Threshold | 0.05 | 0.02 |
| Recall on answerable | 0.9857 | 0.9929 |
| Refusal on negative | 0.95 | 0.95 |

Positive scores: min 0.0132, p10 0.5471, median 0.9698. Negative scores: p90 0.0058, max 0.2722.

## Failures

| ID | Kind | Score | Question | Reason |
|---|---|---|---|---|
| `sf09` | fact | 0.0323 | Что делать при травме? | score 0.0323 is below the threshold |
| `t04` | trap | 0.0132 | Действует ли ещё правило возврата 14 дней? | score 0.0132 is below the threshold |
| `u15` | unanswerable | 0.2722 | Какая гарантия на б/у оборудование? | answered a question the corpus does not cover (score 0.2722) |

`pass` means: for answerable questions the expected document is in top-5, the chunk contains an expected keyword, the score is above the threshold and there is no ACL leak; for unanswerable questions the score is below the threshold and no forbidden document is retrieved.

