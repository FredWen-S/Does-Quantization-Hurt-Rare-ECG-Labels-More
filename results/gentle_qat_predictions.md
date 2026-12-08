# Gentler QAT: predictions (written 2026-12-08, before any run at the new learning rate)

Motivation: at max lr 1e-3, validation macro AUROC fell below the PTQ starting point in every run
(std and bal, all three seeds) and only recovered once the one-cycle schedule had decayed. Standard
QAT then beat PTQ by just +0.0008 macro [-0.0041, +0.0064], and it left the low-frequency group worse
than PTQ did (low drop +0.0076 vs +0.0034). The poster promised to check whether that rare-label gap
survives a gentler schedule.

Change, one variable only: max lr 1e-3 -> 1e-4. Everything else as in `qat.py` (10 epochs, one-cycle
with 10% warm-up, AdamW, wd 1e-2, LSQ scales from PTQ, BN folded, activations fixed at 8 bits, batch
128, same seeds, last epoch kept). Both losses (std, bal) on all three FP32 seeds; output folders
`qat/{std,bal}_w4a8_lr1e-4`. Pooled the same way as `results/three_seeds.md` (seed mean, 2,000 joint
paired resamples of test records). Below, "old" = the lr 1e-3 runs; gstd / gbal = the new runs.

| # | Prediction | Reasoning |
|---|---|---|
| R1 | In every one of the 6 runs, no epoch's val macro AUROC is more than 0.003 below the PTQ start | the dip came from the large early steps; 10x smaller steps should not leave the PTQ basin |
| R2 | gstd macro drop is smaller than W4A8 PTQ's (point estimate, seed mean) | gentle fine-tuning should at least not undo PTQ |
| R3 | gstd macro drop is no smaller than old std's minus 0.002 (i.e. gentler is not clearly better overall) | old std had already recovered by the last epoch |
| R4 | gstd low-group drop is smaller than old std's (point estimate) | smaller updates move the rare-label logits less, so less of the loss-weighted drift towards frequent labels |
| R5 | the 95% CI of G for gstd contains 0 | R4 pulls the old +0.0051 [-0.0010, +0.0120] towards PTQ's -0.0023 |
| R6 | G_gstd - G_gbal is positive but smaller than the old +0.0128 | balancing still shifts the trade-off, but a smaller lr limits how far |
| R7 | gbal high-group drop is smaller than old bal's +0.0089 | the cost of balancing to frequent labels shrinks with the step size |

Results will be marked held / failed against these, without editing this file.
