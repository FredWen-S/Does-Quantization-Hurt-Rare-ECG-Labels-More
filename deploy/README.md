# INT8 phone deployment (Sonim XP8800, Snapdragon 630, 8x Cortex-A53, Android 10)

1. **Export and quantize on the PC** (needs `onnx`, `onnxruntime` 1.32.0, `onnxscript`):

   ```bash
   python -m deploy.export_int8 --run runs/fp32_s0_cpu --data ../data/processed
   ```

   Exports FP32 ONNX (BN folded), builds INT8 with ONNX Runtime static quantization (QDQ, per-channel
   int8 weights, uint8 activations, MinMax on the same 512 calibration records as the PyTorch
   simulation, Gemm outputs kept in float), scores both, and writes the phone's test inputs.

2. **Build the phone runner** (Android NDK + SDK CMake; downloads the matching ORT AAR from Maven Central):

   ```bash
   BUILD_DIR=/c/tmp/ecgb bash deploy/android/build.sh
   ```

   On Windows keep `BUILD_DIR` short: CMake's compiler probes fail past the 260-character path limit.

3. **Run on the phone** (USB, adb authorised, screen on):

   ```bash
   bash deploy/android/run_phone.sh runs/fp32_s0_cpu
   python -m deploy.check_phone --run runs/fp32_s0_cpu --data ../data/processed
   ```

   Pushes the binary, `libonnxruntime.so`, both models and the 2,198 test records (185 MB) to
   `/data/local/tmp/ecg`; checks phone vs PC outputs (pass = identical label sets on >= 99% of records);
   then latency per 10 s record at 1/4/8 threads, each model twice in alternating order with 20 s
   cool-downs, plus 8 threads without spin-waiting.

PC result for seed 0 (2026-11-18): ONNX Runtime INT8 test macro AUROC 0.9176 vs FP32 0.9226 and the
PyTorch W8A8 simulation 0.9203; 7.17 MB -> 2.20 MB. ORT requantizes every tensor (residual adds,
pooling, conv outputs), which the simulation leaves in float; that is the extra 0.003.
