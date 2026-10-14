// Standalone test of the torch-independent runtime + kernel library
// (`make test`): a few kernels against straightforward C++ references.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "npu_kernels.h"

static int fails = 0;
#define CHECK(c, ...)              \
  do {                             \
    if (!(c)) {                    \
      printf("FAIL: " __VA_ARGS__); \
      printf("\n");                \
      fails++;                     \
    }                              \
  } while (0)

static float rnd() { return (float)rand() / RAND_MAX * 2.f - 1.f; }

int main() {
  using namespace npuk;
  // broadcast add: [4,5] + [5] with alpha
  {
    std::vector<float> a(20), b(5), o(20);
    for (auto &x : a) x = rnd();
    for (auto &x : b) x = rnd();
    Cmd c;
    TV to = tv_contig(o.data(), NPU_DT_F32, {4, 5}), ta = tv_contig(a.data(), NPU_DT_F32, {4, 5});
    TV tb = tv_contig(b.data(), NPU_DT_F32, {4, 5});
    tb.st[0] = 0;
    CHECK(elementwise(c, NPU_V_ADD, to, &ta, &tb, nullptr, 0.5f), "add plan");
    c.submit();
    for (int i = 0; i < 20; i++) CHECK(o[i] == std::fma(b[i % 5], 0.5f, a[i]), "add %d", i);
  }
  // softmax over rows
  {
    const int R = 3, C = 300;
    std::vector<float> x(R * C), y(R * C);
    for (auto &v : x) v = rnd() * 5;
    Cmd c;
    TV tx = tv_contig(x.data(), NPU_DT_F32, {R, C}), ty = tv_contig(y.data(), NPU_DT_F32, {R, C});
    CHECK(softmax(c, ty, tx, 1, false), "softmax plan");
    c.submit();
    for (int r = 0; r < R; r++) {
      double mx = -1e30, s = 0;
      for (int k = 0; k < C; k++) mx = std::max(mx, (double)x[r * C + k]);
      for (int k = 0; k < C; k++) s += std::exp(x[r * C + k] - mx);
      for (int k = 0; k < C; k++) {
        double ref = std::exp(x[r * C + k] - mx) / s;
        CHECK(std::fabs(y[r * C + k] - ref) <= 1e-6 + 1e-5 * ref, "softmax %d %d", r, k);
      }
    }
  }
  // matmul with transposed B (nn.Linear layout)
  {
    const int M = 5, N = 7, K = 40;
    std::vector<float> a(M * K), w(N * K), o(M * N);
    for (auto &v : a) v = rnd();
    for (auto &v : w) v = rnd();
    Cmd c;
    TV ta = tv_contig(a.data(), NPU_DT_F32, {1, M, K}), to = tv_contig(o.data(), NPU_DT_F32, {1, M, N});
    TV tb = tv_contig(w.data(), NPU_DT_F32, {1, N, K});
    TV tbt = tb;  // view W^T: [1, K, N] with strides (0, 1, K)
    tbt.sz[1] = K; tbt.sz[2] = N; tbt.st[1] = 1; tbt.st[2] = K; tbt.st[0] = 0;
    ta.st[0] = 0; to.st[0] = 0;
    CHECK(matmul(c, to, ta, tbt, nullptr, 1.f, 0.f, false), "matmul plan");
    c.submit();
    for (int m = 0; m < M; m++)
      for (int n = 0; n < N; n++) {
        float acc = 0;
        for (int k = 0; k < K; k++) acc = std::fma(a[m * K + k], w[n * K + k], acc);
        CHECK(o[m * N + n] == acc, "matmul %d %d", m, n);
      }
  }
  // perf counters advance
  {
    npurt::Perf p0 = npurt::perf_read();
    std::vector<float> a(64), o(64);
    Cmd c;
    TV ta = tv_contig(a.data(), NPU_DT_F32, {64}), to = tv_contig(o.data(), NPU_DT_F32, {64});
    CHECK(copy(c, to, ta), "copy");
    c.submit();
    npurt::Perf d = npurt::perf_read() - p0;
    CHECK(d.v[NPU_PERF_DESCS] == 1 && d.v[NPU_PERF_BYTES_WR] == 256, "perf counters");
  }
  printf(fails ? "libnpu: %d failures\n" : "libnpu: all tests passed\n", fails);
  return fails != 0;
}
