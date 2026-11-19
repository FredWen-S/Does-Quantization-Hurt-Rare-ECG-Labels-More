# INT8 on the phone, FP32 seed 0, 2026-11-18

Device: Sonim XP8800 (sdm660 platform, 8x Cortex-A53 in two clusters, max 2.21 / 1.84 GHz), Android 10,
`interactive` governor, battery saver off, USB connected and charging, battery 29.0 C throughout.
ONNX Runtime 1.32.0 (Android AAR) on the phone and the PC; runner `deploy/android/ecg_bench`.
Raw data: `runs/fp32_s0_cpu/deploy/phone/` (not in git).

## Correctness: passes

| model | test records with identical label set (p >= 0.5), phone vs PC | max abs logit diff | macro AUROC on phone |
|---|---|---|---|
| INT8 | 100% (2,198 / 2,198) | 0 (bit-identical) | 0.9176 |
| FP32 | 100% | 7.6e-6 | 0.9226 |

## Latency per 10 s record (one batch of 7 windows of 2.5 s)

200 timed calls after 20 warm-up calls, cycling over 100 test records; each model run twice in
alternating order with 20 s cool-downs (8 threads without spinning: once). Peak RSS is the whole
process (ONNX Runtime library ~36 MB on disk, model, 8.4 MB of input).

| threads | FP32 median ms | INT8 median ms | INT8 speed-up | INT8 p95 ms | peak RSS FP32 / INT8 MB |
|---|---|---|---|---|---|
| 1 | 104.6 | 65.9 | 1.59x | 66.2 | 55 / 51 |
| 4 | 44.9 | 25.4 | 1.77x | 25.9 | 55 / 52 |
| 8 | 36.1 | 22.3 | 1.62x | 23.6 | 56 / 52 |
| 8, no spin-wait | 67.6 | 45.6 | 1.48x | 46.5 | 56 / 52 |

- At 4 threads INT8 classifies a 10 s ECG in 25 ms, about 400x faster than real time.
- Going from 4 to 8 threads gains only 12% for INT8; the second cluster is slower and the model is small.
- Disabling ONNX Runtime's spin-wait doubles latency at 8 threads, the opposite of what helped
  llama.cpp on this phone (there, spinning threads stalled behind a pre-empted one).
- Peak memory barely changes (55 -> 52 MB): the runtime, not the weights (7.2 -> 2.2 MB), dominates.
- INT8 takes longer to load (about 420 ms vs 125 ms), from graph fusion of the QDQ model at session start.
- Run-to-run spread of medians is at most 3.5%; within-run CV is at most 2.4% except one INT8
  8-thread run (6.9%).
