# Does Quantization Hurt Rare ECG Labels More?

ELEC/COMP 576 (Rice University, Fall 2026) final project — Jiaxuan Wen, Zicong Zhang.

When quantization barely changes macro AUROC, do low-frequency ECG labels lose more than common ones?
We train xresnet1d101 on PTB-XL (71 ECG statements, 3 seeds), quantize it with post-training
quantization (8/4/2-bit weights, 8-bit activations) and with standard vs. class-balanced
quantization-aware training at 4 bits, and measure the rare-label gap

G = mean AUROC drop on evaluable low-frequency labels − mean drop on high-frequency labels,

with paired bootstrap confidence intervals. The INT8 model is deployed with ONNX Runtime on an
8-core Cortex-A53 Android phone.

## Results (three-seed mean, test fold)

| Model | Macro AUROC | G [95% CI] |
|---|---|---|
| FP32 | 0.9249 | — |
| PTQ W8A8 | 0.9237 | −0.0008 [−0.0051, +0.0029] |
| PTQ W4A8 | 0.9189 | −0.0023 [−0.0077, +0.0026] |
| PTQ W2A8 | 0.7920 | +0.0684 [+0.0475, +0.0913] |
| QAT W4A8, standard | 0.9197 | +0.0051 [−0.0010, +0.0120] |
| QAT W4A8, class-balanced | 0.9192 | −0.0076 [−0.0145, −0.0008] |
| QAT W4A8, standard, max lr 1e-4 | 0.9208 | +0.0038 [−0.0013, +0.0093] |
| QAT W4A8, class-balanced, max lr 1e-4 | 0.9229 | −0.0043 [−0.0089, −0.0000] |

- 8- and 4-bit PTQ show no larger loss on rare labels; a clear gap appears only at 2 bits, after collapse.
- Standard QAT repairs frequent labels but not rare ones (low-group drop 0.0076 [0.0016, 0.0144]).
- Class-balanced QAT reverses G, but about half of the change comes from losing AUROC on frequent labels.
- A gentler QAT schedule (max lr 1e-4 instead of 1e-3) removes the early validation dip but leaves the
  same pattern: standard QAT still tilts toward frequent labels, and balancing still flips G
  ([`results/gentle_qat.md`](results/gentle_qat.md)).
- On the phone, INT8 outputs are bit-identical to the PC; one 10 s record takes 25 ms at 4 threads
  (1.77× faster than FP32).

Details: [`report/report.pdf`](report/report.pdf), [`results/`](results/). Predictions were committed
before each experiment (`results/*_predictions.md`) and scored afterwards.

## Layout

| Path | What |
|---|---|
| `scripts/prepare_ptbxl.py` | PTB-XL v1.0.3 → `X_100.npy`, labels, official folds, label statistics |
| `ecgq/` | model (xresnet1d101), data, metrics, fake quantization, rare-label gap + bootstrap |
| `train_fp32.py` | FP32 training (benchmark recipe: 50 epochs, one-cycle, 2.5 s crops) |
| `ptq.py` | PTQ sweep (BN folding, per-channel MSE weight ranges, 8-bit activations) |
| `qat.py`, `qat_compare.py` | 4-bit QAT (LSQ weight step sizes), standard vs. class-balanced, paired comparison |
| `summarize_seeds.py` | three-seed summary with a pooled paired bootstrap |
| `deploy/` | ONNX export, ONNX Runtime INT8, Android runner and phone benchmark |
| `report/` | report source, figure scripts |
| `poster/` | 48 x 36 in poster (`poster/make_figs.py`, then `latexmk -pdf poster.tex`) |
| `tests/` | unit tests for the quantization code (`python -m tests.test_quant`) |

## Reproduce

```bash
pip install -r requirements.txt
# download PTB-XL 1.0.3 from PhysioNet into ../data/, then
python scripts/prepare_ptbxl.py --root ../data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 --out ../data/processed
python train_fp32.py --data ../data/processed --out runs/fp32_s0_cpu --seed 0
python ptq.py --run runs/fp32_s0_cpu --data ../data/processed
python qat.py --run runs/fp32_s0_cpu --data ../data/processed --loss std
python qat.py --run runs/fp32_s0_cpu --data ../data/processed --loss bal
python qat_compare.py --run runs/fp32_s0_cpu --data ../data/processed
python summarize_seeds.py --data ../data/processed --runs runs/fp32_s0_cpu runs/fp32_s1_cpu runs/fp32_s2_cpu

# gentler QAT (max lr 1e-4), for each seed s0, s1, s2:
python qat.py --run runs/fp32_s0_cpu --data ../data/processed --loss std --lr 1e-4 --tag _lr1e-4
python qat.py --run runs/fp32_s0_cpu --data ../data/processed --loss bal --lr 1e-4 --tag _lr1e-4
python qat_compare.py --run runs/fp32_s0_cpu --data ../data/processed --tag w4a8_lr1e-4
# then pool all three seeds, including the gentle runs (writes results/gentle_qat.md)
python summarize_seeds.py --data ../data/processed --runs runs/fp32_s0_cpu runs/fp32_s1_cpu runs/fp32_s2_cpu --gentle
```

The FP32, PTQ and standard QAT commands above are shown for seed 0; repeat them with `--seed 1/2` and
`runs/fp32_s1_cpu`, `runs/fp32_s2_cpu` for the other seeds. The report's tables and figures come from
`python -m report.make_data --data ../data/processed` and `python report/make_figs.py`, then `latexmk -pdf report.tex` in `report/`.

Phone deployment: see [`deploy/README.md`](deploy/README.md). Trained models and predictions (`runs/`)
are not in the repository.

Data: PTB-XL (Wagner et al., 2020), PhysioNet, CC BY 4.0.
