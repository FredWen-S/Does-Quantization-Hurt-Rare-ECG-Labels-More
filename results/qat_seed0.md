# QAT results, FP32 seed 0, W4A8 (2026-11-18)

Setup as in `results/qat_predictions.md` (written before these runs; not edited). Test fold, 2,000
paired bootstrap resamples. Drops are FP32 minus quantized (positive = worse); G = low drop - high drop
over the evaluable labels (low 15 of 37, mid 24, high 10). Raw output: `runs/fp32_s0_cpu/qat/`.

## Test results

| model | macro AUROC (71) | macro drop | low drop | mid drop | high drop | G |
|---|---|---|---|---|---|---|
| FP32 | 0.9226 | | | | | |
| W4A8 PTQ | 0.9148 | +0.0078 | +0.0042 | +0.0111 | +0.0071 | -0.0029 [-0.0107, +0.0042] |
| std QAT | 0.9169 | +0.0057 | +0.0044 | +0.0046 | +0.0029 | +0.0015 [-0.0067, +0.0100] |
| bal QAT | 0.9198 | +0.0028 | +0.0015 | +0.0106 | +0.0096 | -0.0082 [-0.0168, +0.0004] |

Paired differences (same resamples):

| quantity | estimate | 95% CI |
|---|---|---|
| **G_std - G_bal** (positive = balancing shrinks the gap) | **+0.0096** | **[+0.0037, +0.0158]** |
| low drop, std - bal | +0.0029 | [-0.0025, +0.0089] |
| macro drop, std - bal | +0.0029 | [-0.0031, +0.0089] |
| macro drop, PTQ - std QAT | +0.0021 | [-0.0046, +0.0097] |
| macro drop, PTQ - bal QAT | +0.0050 | [-0.0031, +0.0138] |

Mean AUROC split by evaluability (no bootstrap):

| model | 49 evaluable labels | 22 low labels with < 10 test positives |
|---|---|---|
| FP32 | 0.9339 | 0.8975 |
| W4A8 PTQ | 0.9258 | 0.8905 |
| std QAT | 0.9298 | 0.8884 |
| bal QAT | 0.9263 | 0.9054 |

Training curves: both runs first fell below their PTQ start (val 0.9162; std down to 0.9102 at
epoch 5, bal down to 0.9006 at epoch 3) and recovered as the one-cycle learning rate decayed
(final val: std 0.9254, bal 0.9232). The last epoch is used; no checkpoint selection.

## Predictions

| # | Prediction | Result | Verdict |
|---|---|---|---|
| Q1 | std QAT has a smaller macro-AUROC drop than W4A8 PTQ | 0.0057 vs 0.0078; paired difference +0.0021 [-0.0046, +0.0097] | held (point estimate only; CI includes 0) |
| Q2 | std QAT test macro AUROC within 0.01 of FP32 | 0.9169, drop 0.0057 | held |
| Q3 | G_std - G_bal > 0 | +0.0096 | held |
| Q4 | 95% CI of G_std - G_bal contains 0 | [+0.0037, +0.0158] | **failed** |
| Q5 | bal macro drop no more than 0.005 worse than std | bal is 0.0029 better | held |

## Reading

- Q4 failed because balancing changed G more than expected, but **mostly by making the frequent labels
  worse, not the rare ones better**. Going from std to bal, the high-group drop grows by 0.0067
  (0.0029 -> 0.0096) and the mid-group drop by 0.0060, while the evaluable low-group drop shrinks by only
  0.0029 with a CI that includes 0. A smaller G here is a redistribution, not a rare-label gain.
- bal's better 71-label macro AUROC comes entirely from the 22 low labels with fewer than 10 test
  positives (0.9054 vs std's 0.8884), whose AUROCs are too noisy to evaluate individually. On the 49 evaluable
  labels std QAT is best (0.9298 vs bal 0.9263 and PTQ 0.9258).
- QAT's recovery over PTQ is small at 4 bits (0.002 macro, CI includes 0): PTQ with MSE weight clipping
  already keeps most of the accuracy.
- One FP32 seed. Seeds 1 and 2 are needed before calling the G_std - G_bal interval robust.
