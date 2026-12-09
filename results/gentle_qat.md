# Three seeds, PTQ and QAT (3 FP32 runs, test fold, 2000 pooled paired resamples)

FP32 test macro AUROC per seed: 0.9226, 0.9252, 0.9269 (mean 0.9249). Evaluable labels: low 15 of 37, mid 24, high 10.

Drops are FP32 minus quantized (positive = worse). Mean = seed mean; the interval resamples test records jointly for all seeds and models (test-set uncertainty for these three models, not seed-to-seed).

## Per configuration: seed mean [95% CI]

| config | macro drop | low drop | mid drop | high drop | **G** |
|---|---|---|---|---|---|
| w8a8 | +0.0012 [-0.0006, +0.0030] | -0.0001 [-0.0044, +0.0034] | +0.0023 [+0.0011, +0.0035] | +0.0007 [-0.0003, +0.0016] | **-0.0008 [-0.0051, +0.0029]** |
| w4a8 | +0.0060 [+0.0036, +0.0082] | +0.0034 [-0.0018, +0.0082] | +0.0096 [+0.0075, +0.0118] | +0.0057 [+0.0043, +0.0072] | **-0.0023 [-0.0077, +0.0026]** |
| w2a8 | +0.1329 [+0.1208, +0.1483] | +0.1852 [+0.1649, +0.2074] | +0.1466 [+0.1377, +0.1552] | +0.1168 [+0.1106, +0.1228] | **+0.0684 [+0.0475, +0.0913]** |
| std | +0.0052 [-0.0004, +0.0099] | +0.0076 [+0.0016, +0.0144] | +0.0060 [+0.0041, +0.0081] | +0.0025 [+0.0013, +0.0037] | **+0.0051 [-0.0010, +0.0120]** |
| bal | +0.0057 [+0.0018, +0.0096] | +0.0013 [-0.0054, +0.0079] | +0.0133 [+0.0108, +0.0159] | +0.0089 [+0.0070, +0.0109] | **-0.0076 [-0.0145, -0.0008]** |
| gstd | +0.0041 [+0.0008, +0.0071] | +0.0057 [+0.0008, +0.0110] | +0.0049 [+0.0031, +0.0066] | +0.0019 [+0.0008, +0.0030] | **+0.0038 [-0.0013, +0.0093]** |
| gbal | +0.0020 [-0.0016, +0.0052] | +0.0001 [-0.0044, +0.0041] | +0.0064 [+0.0046, +0.0082] | +0.0044 [+0.0030, +0.0057] | **-0.0043 [-0.0089, -0.0000]** |

## Per seed (s0 / s1 / s2)

| config | macro drop | G |
|---|---|---|
| w8a8 | +0.0024 / +0.0011 / +0.0002 | +0.0019 / -0.0019 / -0.0023 |
| w4a8 | +0.0078 / +0.0046 / +0.0056 | -0.0029 / -0.0065 / +0.0025 |
| w2a8 | +0.1342 / +0.1484 / +0.1162 | +0.0806 / +0.0565 / +0.0681 |
| std | +0.0057 / +0.0058 / +0.0040 | +0.0015 / +0.0028 / +0.0111 |
| bal | +0.0028 / +0.0072 / +0.0072 | -0.0082 / -0.0123 / -0.0024 |
| gstd | +0.0050 / +0.0052 / +0.0022 | +0.0028 / +0.0038 / +0.0047 |
| gbal | +0.0023 / +0.0017 / +0.0021 | -0.0033 / -0.0049 / -0.0048 |

## Comparisons

| quantity | s0 / s1 / s2 | mean | 95% CI |
|---|---|---|---|
| G_std-G_bal | +0.0096 / +0.0151 / +0.0135 | +0.0128 | [+0.0066, +0.0204] |
| low_drop std-bal | +0.0029 / +0.0095 / +0.0065 | +0.0063 | [+0.0002, +0.0138] |
| mid_drop bal-std | +0.0060 / +0.0090 / +0.0068 | +0.0073 | [+0.0052, +0.0094] |
| high_drop bal-std | +0.0067 / +0.0057 / +0.0070 | +0.0065 | [+0.0049, +0.0080] |
| macro_drop w4a8-std | +0.0021 / -0.0012 / +0.0016 | +0.0008 | [-0.0041, +0.0064] |
| eval49_drop w4a8-std | +0.0040 / -0.0008 / +0.0003 | +0.0011 | [-0.0017, +0.0038] |
| eval49_drop bal-std | +0.0034 / +0.0027 / +0.0028 | +0.0030 | [+0.0005, +0.0052] |
| G_gstd-G_gbal | +0.0061 / +0.0087 / +0.0095 | +0.0081 | [+0.0046, +0.0123] |
| low_drop gstd-gbal | +0.0033 / +0.0062 / +0.0074 | +0.0056 | [+0.0021, +0.0097] |
| mid_drop gbal-gstd | +0.0007 / +0.0015 / +0.0025 | +0.0016 | [+0.0004, +0.0027] |
| high_drop gbal-gstd | +0.0028 / +0.0025 / +0.0021 | +0.0025 | [+0.0016, +0.0033] |
| macro_drop w4a8-gstd | +0.0028 / -0.0006 / +0.0034 | +0.0019 | [-0.0012, +0.0052] |
| macro_drop std-gstd | +0.0007 / +0.0006 / +0.0018 | +0.0010 | [-0.0026, +0.0042] |
| low_drop std-gstd | -0.0004 / -0.0007 / +0.0068 | +0.0019 | [-0.0014, +0.0055] |
| G_std-G_gstd | -0.0014 / -0.0010 / +0.0064 | +0.0013 | [-0.0021, +0.0050] |
| high_drop bal-gbal | +0.0049 / +0.0035 / +0.0053 | +0.0045 | [+0.0033, +0.0059] |
| eval49_drop w4a8-gstd | +0.0039 / -0.0005 / +0.0038 | +0.0024 | [-0.0001, +0.0047] |
| eval49_drop gbal-gstd | -0.0001 / -0.0006 / -0.0006 | -0.0005 | [-0.0019, +0.0007] |

eval49 = mean over the 49 evaluable labels (excludes the 22 low labels with < 10 test positives).

## Predictions scored (R1-R7 from `gentle_qat_predictions.md`, unedited)

| # | Prediction | Result | Verdict |
|---|---|---|---|
| R1 | no epoch's val macro AUROC more than 0.003 below the PTQ start, in all 6 runs | worst epoch minus PTQ start is >= 0 in every run (no epoch fell below the start at all; logs `qat_s*_lr1e-4.log`) | held |
| R2 | gstd macro drop < W4A8 PTQ's | +0.0041 vs +0.0060 | held |
| R3 | gstd macro drop >= old std's - 0.002 | +0.0041 >= +0.0052 - 0.002 = +0.0032 (std - gstd = +0.0010 [-0.0026, +0.0042]) | held |
| R4 | gstd low-group drop < old std's | +0.0057 vs +0.0076 (difference +0.0019 [-0.0014, +0.0055]) | held, but only seed 2 moves (s0 / s1 / s2: -0.0004 / -0.0007 / +0.0068) |
| R5 | 95% CI of G_gstd contains 0 | +0.0038 [-0.0013, +0.0093] | held |
| R6 | G_gstd - G_gbal positive and < +0.0128 | +0.0081 [+0.0046, +0.0123] | held |
| R7 | gbal high-group drop < old bal's +0.0089 | +0.0044 (bal - gbal = +0.0045 [+0.0033, +0.0059]) | held |

7 of 7 held.

## Reading

- The lower learning rate removed the early dip completely: no epoch in any of the 6 runs went below the PTQ starting point, where at max lr 1e-3 every run did.
- Overall accuracy barely changes with the gentler schedule (std - gstd macro drop +0.0010, CI spans 0). Gentle QAT is still not clearly better than W4A8 PTQ (+0.0019 [-0.0012, +0.0052]).
- The rare-label gap shrinks a little but does not go away: G is +0.0051 at lr 1e-3 and +0.0038 at lr 1e-4, and the difference (+0.0013 [-0.0021, +0.0050]) is within noise. PTQ alone had G = -0.0023. So standard QAT still tilts the trade-off slightly towards frequent labels compared with PTQ; a smaller step size does not fix that.
- Balancing still flips the sign of G (gbal -0.0043 [-0.0089, -0.0000]), and at lr 1e-4 it costs the frequent labels about half as much as before (high drop +0.0044 vs +0.0089). gbal has the smallest macro drop of any 4-bit configuration (+0.0020).
- R4's "held" rests on one seed; with three seeds it should be read as no detectable change in the low-group drop.
