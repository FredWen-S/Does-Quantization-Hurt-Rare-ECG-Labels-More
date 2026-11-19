#!/usr/bin/env bash
# Run the FP32 and INT8 ONNX models on the phone over adb (USB connected, screen on).
#   bash deploy/android/run_phone.sh runs/fp32_s0_cpu
# Needs: deploy/android/out/{ecg_bench,libonnxruntime.so} (build.sh) and <run>/deploy/ (export_int8.py).
# Results go to <run>/deploy/phone/: device.txt, eval_{fp32,int8}.txt, phone_{fp32,int8}_logits.bin,
# bench.csv. Then: python -m deploy.check_phone --run <run>
set -euo pipefail
RUN="${1:?usage: run_phone.sh RUN_DIR}"
ADB="${ADB:-$LOCALAPPDATA/Android/Sdk/platform-tools/adb.exe}"
HERE="$(cd "$(dirname "$0")" && pwd)"
D=/data/local/tmp/ecg
OUT="$RUN/deploy/phone"
THREADS="${THREADS:-1 4 8}"
ITERS="${ITERS:-200}"
mkdir -p "$OUT"
export MSYS_NO_PATHCONV=1   # keep /data/... paths intact under Git Bash
# ...which also stops /c/... host paths being converted for the Windows adb.exe: convert those by hand
lp() { if command -v cygpath >/dev/null; then cygpath -w "$1"; else echo "$1"; fi; }

[ "$("$ADB" get-state 2>/dev/null)" = "device" ] || { echo "no phone over adb"; exit 1; }
{
  echo "model: $("$ADB" shell getprop ro.product.model)"
  echo "android: $("$ADB" shell getprop ro.build.version.release)"
  echo "soc: $("$ADB" shell getprop ro.board.platform)"
  echo "governor cpu0: $("$ADB" shell cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  echo "max freq cpu0/cpu4 (kHz): $("$ADB" shell cat /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq) $("$ADB" shell cat /sys/devices/system/cpu/cpu4/cpufreq/cpuinfo_max_freq)"
  echo "date: $(date -Iseconds)"
} | tee "$OUT/device.txt"

"$ADB" shell mkdir -p $D
for f in "$HERE/out/ecg_bench" "$HERE/out/libonnxruntime.so" \
         "$RUN/deploy/model_fp32.onnx" "$RUN/deploy/model_int8.onnx" "$RUN/deploy/test_windows.bin"; do
  "$ADB" push -q "$(lp "$f")" $D/
done
"$ADB" shell chmod 755 $D/ecg_bench
temp() { "$ADB" shell cat /sys/class/power_supply/battery/temp; }

# 1. correctness: every test record through both models (4 threads)
for m in int8 fp32; do
  "$ADB" shell "cd $D && ./ecg_bench model_$m.onnx eval test_windows.bin logits_$m.bin --threads 4" \
    | tee "$OUT/eval_$m.txt"
  "$ADB" pull -q $D/logits_$m.bin "$(lp "$OUT")/phone_${m}_logits.bin"
done

# 2. latency per 10 s record (batch of 7 windows); alternate models, cool down between runs
echo "model,threads,spin,iters,mean_ms,median_ms,p5_ms,p95_ms,cv,load_ms,peak_rss_MB,battery_temp_dC" > "$OUT/bench.csv"
for t in $THREADS; do
  for m in int8 fp32 fp32 int8; do
    sleep 20
    line=$("$ADB" shell "cd $D && ./ecg_bench model_$m.onnx bench test_windows.bin --threads $t --iters $ITERS")
    echo "$line,$(temp)" | tr -d '\r' | tee -a "$OUT/bench.csv"
  done
  if [ "$t" = 8 ]; then   # all cores busy: also try without spin-waiting (see the A53 llama.cpp notes)
    for m in int8 fp32; do
      sleep 20
      line=$("$ADB" shell "cd $D && ./ecg_bench model_$m.onnx bench test_windows.bin --threads 8 --no-spin --iters $ITERS")
      echo "$line,$(temp)" | tr -d '\r' | tee -a "$OUT/bench.csv"
    done
  fi
done
echo "done -> $OUT"
