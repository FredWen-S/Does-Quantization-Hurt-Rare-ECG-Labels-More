// ONNX Runtime benchmark / evaluation runner for the ECG models on Android (arm64, adb shell).
//
//   ecg_bench MODEL.onnx eval  WINDOWS.bin OUT_LOGITS.bin [--threads T] [--no-spin]
//       Runs every record (7 consecutive 12x250 float32 windows) through the model, one record per
//       call (batch 7), and writes float32 logits (n_windows x n_labels) for checking on the PC.
//
//   ecg_bench MODEL.onnx bench WINDOWS.bin [--threads T] [--no-spin] [--warmup W] [--iters N]
//                                          [--records R]
//       Latency of one 10 s record (= one batch of 7 windows), cycling over the first R records.
//       Prints one CSV line:
//       model,threads,spin,iters,mean_ms,median_ms,p5_ms,p95_ms,cv,load_ms,peak_rss_MB
//
// Peak RSS is VmHWM from /proc/self/status at exit (whole process, includes the ORT library). In
// bench mode only the first R records (default 100, 8.4 MB) are read; in eval mode the whole file is.
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace {
constexpr int64_t kWin = 7, kLeads = 12, kLen = 250;
constexpr size_t kRecordFloats = kWin * kLeads * kLen;

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// Reads at most max_records records (all if 0). Bench mode reads only what it cycles over, so the
// reported peak RSS is the model plus a few MB of input, not the whole 185 MB test file.
std::vector<float> read_floats(const char* path, size_t max_records = 0) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(2); }
  size_t bytes = f.tellg();
  const size_t rec_bytes = kRecordFloats * sizeof(float);
  if (bytes % rec_bytes != 0) {
    std::fprintf(stderr, "%s: size %zu is not a whole number of records\n", path, bytes);
    std::exit(2);
  }
  if (max_records && bytes > max_records * rec_bytes) bytes = max_records * rec_bytes;
  std::vector<float> v(bytes / sizeof(float));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), bytes);
  return v;
}

double peak_rss_mb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024.0;
  return -1;
}

const char* arg(int argc, char** argv, const char* name, const char* def) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
  return def;
}
bool flag(int argc, char** argv, const char* name) {
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return true;
  return false;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s MODEL.onnx eval|bench WINDOWS.bin [OUT.bin] [options]\n", argv[0]);
    return 1;
  }
  const char* model_path = argv[1];
  const std::string mode = argv[2];
  const int threads = std::atoi(arg(argc, argv, "--threads", "4"));
  const bool spin = !flag(argc, argv, "--no-spin");

  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ecg_bench");
  Ort::SessionOptions so;
  so.SetIntraOpNumThreads(threads);
  so.SetInterOpNumThreads(1);
  so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  so.AddConfigEntry("session.intra_op.allow_spinning", spin ? "1" : "0");
  double t0 = now_ms();
  Ort::Session session(env, model_path, so);
  const double load_ms = now_ms() - t0;

  const size_t bench_records = std::atoi(arg(argc, argv, "--records", "100"));
  std::vector<float> data = read_floats(argv[3], mode == "bench" ? bench_records : 0);
  const size_t n_records = data.size() / kRecordFloats;
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const std::array<int64_t, 3> shape{kWin, kLeads, kLen};
  const char* in_names[] = {"x"};
  const char* out_names[] = {"logits"};

  auto run_record = [&](size_t r) {
    Ort::Value in = Ort::Value::CreateTensor<float>(mem, data.data() + r * kRecordFloats,
                                                    kRecordFloats, shape.data(), shape.size());
    return session.Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 1);
  };

  if (mode == "eval") {
    if (argc < 5) { std::fprintf(stderr, "eval needs OUT_LOGITS.bin\n"); return 1; }
    std::ofstream out(argv[4], std::ios::binary);
    size_t n_labels = 0;
    double t = now_ms();
    for (size_t r = 0; r < n_records; ++r) {
      auto res = run_record(r);
      auto info = res[0].GetTensorTypeAndShapeInfo();
      n_labels = info.GetShape()[1];
      out.write(reinterpret_cast<const char*>(res[0].GetTensorData<float>()),
                info.GetElementCount() * sizeof(float));
    }
    std::printf("eval,%s,records=%zu,labels=%zu,threads=%d,total_s=%.1f,peak_rss_MB=%.1f\n",
                model_path, n_records, n_labels, threads, (now_ms() - t) / 1000.0, peak_rss_mb());
    return 0;
  }

  if (mode == "bench") {
    const int warmup = std::atoi(arg(argc, argv, "--warmup", "20"));
    const int iters = std::atoi(arg(argc, argv, "--iters", "200"));
    const size_t records = std::min<size_t>(n_records, bench_records);
    for (int i = 0; i < warmup; ++i) run_record(i % records);
    std::vector<double> ms(iters);
    for (int i = 0; i < iters; ++i) {
      double t = now_ms();
      run_record(i % records);
      ms[i] = now_ms() - t;
    }
    std::vector<double> s = ms;
    std::sort(s.begin(), s.end());
    const double mean = std::accumulate(ms.begin(), ms.end(), 0.0) / iters;
    double var = 0;
    for (double v : ms) var += (v - mean) * (v - mean);
    const double cv = std::sqrt(var / iters) / mean;
    auto pct = [&](double p) { return s[std::min<size_t>(iters - 1, size_t(p * iters))]; };
    std::printf("%s,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.4f,%.1f,%.1f\n", model_path, threads, spin ? 1 : 0,
                iters, mean, pct(0.5), pct(0.05), pct(0.95), cv, load_ms, peak_rss_mb());
    return 0;
  }
  std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
  return 1;
}
