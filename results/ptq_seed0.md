# PTQ sweep, FP32 seed 0 (CPU run), 2026-11-18

Source: `runs/fp32_s0_cpu/ptq/summary.md` (not in git). One seed only; seeds 1 and 2 pending.

FP32 test macro AUROC 0.9226. Per-channel symmetric weights (MSE range), 8-bit per-tensor activations
calibrated on 512 training records, all conv/linear layers quantized. Test fold, 2,000 paired bootstrap
resamples. Drop = FP32 - quantized AUROC (positive = worse). G = low-group drop - high-group drop.
Evaluable labels: low 15 of 37, mid 24, high 10.

| config | weights MB | macro AUROC | macro drop | low drop | mid drop | high drop | G |
|---|---|---|---|---|---|---|---|
| FP32 | 7.17 | 0.9226 | | | | | |
| W8A8 | 1.87 | 0.9203 | +0.0024 [-0.0002, +0.0049] | +0.0035 [-0.0026, +0.0089] | +0.0024 [+0.0007, +0.0042] | +0.0016 [+0.0004, +0.0028] | +0.0019 [-0.0043, +0.0073] |
| W4A8 | 0.98 | 0.9148 | +0.0078 [+0.0038, +0.0118] | +0.0042 [-0.0036, +0.0113] | +0.0111 [+0.0082, +0.0141] | +0.0071 [+0.0050, +0.0091] | -0.0029 [-0.0107, +0.0042] |
| W2A8 | 0.54 | 0.7884 | +0.1342 [+0.1193, +0.1513] | +0.1914 [+0.1610, +0.2240] | +0.1588 [+0.1466, +0.1714] | +0.1108 [+0.1033, +0.1183] | +0.0806 [+0.0503, +0.1142] |

(MB counts quantized weights plus 32-bit biases and per-channel scales.)

## What it says (seed 0 only)

- In the regime the main question is about (macro AUROC barely moves: W8A8 -0.002, W4A8 -0.008),
  there is no evidence that rare labels lose more. Both intervals on G contain 0; at W4A8 the
  point estimate is even slightly negative, and the mid group, not the low group, drops most.
- The intervals bound the effect: at W4A8, rare labels lose at most about 0.004 AUROC more than
  common ones (upper CI of G), at the 95% level, for this seed.
- At W2A8 the model degrades heavily (macro -0.134), and there rare labels clearly lose more:
  G = +0.081 [+0.050, +0.114]. The disproportionate loss appears only once aggregate accuracy
  has already collapsed, so it would not be hidden by the aggregate score.
- The low group's interval is 3.7-4.8x wider than the high group's, as expected from its few positives.

## Predictions (from `ptq_predictions.md`, committed before results): 3 of 6 held

| # | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | W8A8 macro drop < 0.005 and G CI contains 0 | drop 0.0024; G CI [-0.0043, +0.0073] | held |
| P2 | W4A8 macro drop in [0.005, 0.05] | 0.0078 | held |
| P3 | W4A8 G point estimate > 0 | -0.0029 | failed |
| P4 | W4A8 G CI wider than 0.02 | 0.0149 | failed (narrower than expected) |
| P5 | W2A8 macro AUROC < 0.75 | 0.7884 | failed (degraded, but less than predicted) |
| P6 | low-group CI at least 2x the high-group CI at every bit width | 4.8x, 3.7x, 4.2x | held |
