# PTQ predictions (written 2026-11-18, before any PTQ result exists)

Setup: FP32 xresnet1d101 seed 0 (CPU run), PTQ with BN folding, per-channel symmetric weights
(MSE-searched range), 8-bit per-tensor activations calibrated on 512 training records, all layers
quantized. Test fold, 2,000 paired bootstrap resamples. Drop = FP32 AUROC - quantized AUROC.
G = mean drop over the 15 evaluable low-frequency labels - mean drop over the 10 high-frequency labels.

| # | Prediction | Reasoning |
|---|---|---|
| P1 | W8A8: macro-AUROC drop < 0.005, and the 95% CI of G contains 0 | 8-bit per-channel PTQ is near lossless for CNNs |
| P2 | W4A8: macro-AUROC drop between 0.005 and 0.05 | 4-bit PTQ without QAT usually costs something on small models |
| P3 | W4A8: point estimate of G > 0 (rare labels lose more) | Hooker et al.: the tail loses most under compression |
| P4 | W4A8: the CI of G is wider than 0.02, so G may not be significant | only 15 low labels, 322 low-group test positives |
| P5 | W2A8: macro AUROC < 0.75 (near collapse) | ternary weights everywhere, no fine-tuning |
| P6 | For every bit width, the low group's CI is at least twice as wide as the high group's | far fewer positives per label |

Each prediction will be marked held / failed in `ptq_seed0.md` once the sweep finishes; none will be edited.
