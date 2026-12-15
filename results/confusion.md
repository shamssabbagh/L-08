# Confusion Matrix Evaluation vs. Human Labels

Evaluated **10** rows (`Positive = meaning kept`).

## Summary Metrics

| Predictor | TP | FP | FN | TN | Accuracy | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Judge (`meaning_preserved`) | 1 | 3 | 3 | 3 | 0.400 | 0.250 | 0.250 |
| Cosine (`cosine_sim >= 0.85`) | 2 | 4 | 2 | 2 | 0.400 | 0.333 | 0.500 |

**Conclusion:** Both tie on accuracy (40.00%); LLM Judge precision/recall = 0.25/0.25 vs cosine>=0.85 = 0.33/0.50.

## Per-Row Comparison

| id | text | noise | level | human_kept | judge | cosine_sim | cosine>=0.85 |
| --- | --- | --- | ---: | --- | --- | ---: | --- |
| 1 | t1.txt | char | 0.4 | True | True | 0.9583 | True |
| 2 | t1.txt | word | 0.4 | False | False | 0.4401 | False |
| 3 | t1.txt | char | 0.2 | False | False | 0.9495 | True |
| 4 | t4.txt | word | 0.4 | False | False | 0.3534 | False |
| 5 | t2.txt | char | 0.4 | False | True | 0.9478 | True |
| 6 | t2.txt | char | 0.2 | True | False | 0.9672 | True |
| 7 | t4.txt | word | 0.2 | True | False | 0.7739 | False |
| 8 | t2.txt | none | 0.0 | False | True | 0.9737 | True |
| 9 | t2.txt | word | 0.2 | True | False | 0.7367 | False |
| 10 | t3.txt | none | 0.0 | False | True | 0.8710 | True |
