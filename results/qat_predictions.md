# QAT predictions (written 2026-11-18, before any full QAT run; W4A8 PTQ result not yet seen)

Setup: seed 0 FP32 run, W4A8, BN statically folded, LSQ weight scales initialised from PTQ,
10 epochs, AdamW one-cycle max lr 1e-3. "std" = plain BCE; "bal" = per-label weights
min(10, median(n)/n_j) rescaled to mean 1. Test fold, 2,000 paired bootstrap resamples.

| # | Prediction | Reasoning |
|---|---|---|
| Q1 | std QAT has a smaller macro-AUROC drop than W4A8 PTQ | QAT normally recovers most of the 4-bit loss |
| Q2 | std QAT test macro AUROC within 0.01 of FP32 (0.9226) | 1.9M-parameter CNN, 4-bit weights, 8-bit activations |
| Q3 | point estimate G_std - G_bal > 0 (balancing shrinks the gap) | extra gradient on rare labels during fine-tuning |
| Q4 | the 95% CI of G_std - G_bal contains 0 | 15 low labels with ~322 test positives in total; effect likely small |
| Q5 | bal's macro-AUROC drop is no more than 0.005 worse than std's | reweighting is capped at 10x and normalised to mean 1 |

Results will be marked held / failed against these, without editing this file.
