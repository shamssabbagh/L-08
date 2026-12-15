# A/B Paired Permutation Test — Version A vs. Version B

- **Pairing:** `20` pairs matched on `(text, noise, level)` from `results/A.csv` and `results/B.csv`.
- **Null hypothesis ($H_0$):** Version B is not better than Version A ($\mu_{B - A} \le 0$).
- **Test:** One-sided paired sign-flip permutation test (`10,000` flips, `seed = 0`).

| Metric | Mean A | Mean B | Mean Diff (B − A) | SD Diff | Effect Size (mean/sd) | One-sided p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `judge_score` | 2.3500 | 2.3500 | +0.0000 | 0.6489 | +0.0000 | 0.6274 |
| `cosine_sim` | 0.7903 | 0.7945 | +0.0042 | 0.0225 | +0.1854 | 0.2174 |

## Conclusion

We fail to reject H0 at α=0.05: Version B does not significantly improve over Version A on judge_score (Δ=+0.0000, p=0.6274, d=+0.000) or cosine_sim (Δ=+0.0042, p=0.2174, d=+0.185).
