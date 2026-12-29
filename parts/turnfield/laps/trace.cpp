// The slow steps of tracing papyrus in a slab of scan, all in memory. Same sums as st.c, nrm.py, pol.c, surf.py, graph.py and frag.py.
// g++ -O3 -march=native -mprefer-vector-width=512 -ffast-math -fopenmp -shared -fPIC trace.cpp -o libtrace.so
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "four.h"
#include <omp.h>
#include <parallel/algorithm>
#include <vector>
using namespace std;
typedef vector<float> vf;

struct Kernel { float g[9], d[9]; };
static Kernel kernel(float sigma) {  // a Gaussian over nine places and its slope
  Kernel k; double s = 0, q = 0;
  for (int i = -4; i <= 4; i++) s += k.g[i + 4] = exp(-i * i / (2 * sigma * sigma));
  for (int i = 0; i < 9; i++) { k.g[i] /= s; k.d[i] = (i - 4) * k.g[i]; q += (i - 4) * k.d[i]; }
  for (int i = 0; i < 9; i++) k.d[i] /= q;
  return k;
}
static inline long held(long v, long n) { return v < 0 ? 0 : v >= n ? n - 1 : v; }

// Nine-tap sums. Written out, so that the compiler keeps each sum in a register.
#define NINE(w, v) (w[0] * v(0) + w[1] * v(1) + w[2] * v(2) + w[3] * v(3) + w[4] * v(4) + w[5] * v(5) + w[6] * v(6) + w[7] * v(7) + w[8] * v(8))
static void down(const float *const *row, const float *w, float *__restrict o, int n) {
  const float *a = row[0], *b = row[1], *c = row[2], *d = row[3], *e = row[4], *f = row[5], *g = row[6], *h = row[7], *i = row[8];
  #pragma GCC ivdep
  for (int x = 0; x < n; x++) o[x] = w[0] * a[x] + w[1] * b[x] + w[2] * c[x] + w[3] * d[x] + w[4] * e[x] + w[5] * f[x] + w[6] * g[x] + w[7] * h[x] + w[8] * i[x];
}
static void along(const float *p, const float *w, float *__restrict o, int n) {  // o[x] from p[x] to p[x + 8]
  #define PLACE(i) p[x + i]
  #pragma GCC ivdep
  for (int x = 0; x < n; x++) o[x] = NINE(w, PLACE);
}

// Blurred slopes in z, y and x over one plane of a tile, from nine planes of the scan. Call it for one plane after another.
struct Slopes {
  int H, W; vf seen[9], b, c, e, f, h, gz, gy, gx;
  Slopes(int H, int W) : H(H), W(W), b(H * W), c(H * W), e(W), f(W), h(W), gz(H * W), gy(H * W), gx(H * W) { for (auto &v : seen) v.resize(H * W); }
  void see(const uint8_t *__restrict p, float *__restrict o, float air) { for (int x = 0; x < H * W; x++) o[x] = p[x] ? (float)p[x] : air; }
  void read(const uint8_t *k, int z, const Kernel &K, float air, bool first) {  // slopes at plane z + 4 of k
    for (int i = first ? 0 : 8; i < 9; i++) see(k + (size_t)(z + i) * H * W, seen[(z + i) % 9].data(), air);
    const float *p[9]; for (int i = 0; i < 9; i++) p[i] = seen[(z + i) % 9].data();
    for (int y = 0; y < H; y++) { const float *r[9]; for (int i = 0; i < 9; i++) r[i] = p[i] + y * W; down(r, K.g, &b[y * W], W); down(r, K.d, &c[y * W], W); }
    for (int y = 4; y < H - 4; y++) { const float *B[9], *C[9]; for (int i = 0; i < 9; i++) B[i] = &b[(y + i - 4) * W], C[i] = &c[(y + i - 4) * W];
      down(B, K.g, e.data(), W); down(B, K.d, f.data(), W); down(C, K.g, h.data(), W);
      along(e.data(), K.d, &gx[y * W + 4], W - 8); along(f.data(), K.g, &gy[y * W + 4], W - 8); along(h.data(), K.g, &gz[y * W + 4], W - 8); }
  }
};
// Copies a tile of scan: ends repeat in z, empty beyond the sides.
static bool tile(const uint8_t *V, long Z, long Y, long X, long z0, long y0, long x0, int D, int H, int W, uint8_t *k) {
  uint8_t any = 0; memset(k, 0, (size_t)D * H * W); long a = max(0L, -x0), b = min((long)W, X - x0); if (b <= a) return false;
  for (int z = 0; z < D; z++) for (int y = 0; y < H; y++) { long yy = y0 + y; if (yy < 0 || yy >= Y) continue;
    uint8_t *q = k + ((long)z * H + y) * W; memcpy(q + a, V + (held(z0 + z, Z) * Y + yy) * X + x0 + a, b - a); for (long x = a; x < b; x++) any |= q[x]; }
  return any;
}
static void blur(const float *in, float *out, long Z, long Y, long X, int axis, double s) {  // mirrored at the ends, as scipy's
  int r = int(3 * s + .5); vector<float> w(2 * r + 1); double t = 0; for (int i = -r; i <= r; i++) t += exp(-.5 * i * i / s / s); for (int i = -r; i <= r; i++) w[i + r] = exp(-.5 * i * i / s / s) / t;
  auto at = [](long v, long n) { while (v < 0 || v >= n) v = v < 0 ? -v - 1 : 2 * n - 1 - v; return v; };
  #pragma omp parallel for
  for (long z = 0; z < Z; z++) for (long y = 0; y < Y; y++) { float *o = out + (z * Y + y) * X; memset(o, 0, 4 * X);
    for (int i = -r; i <= r; i++) { float u = w[i + r];
      if (axis == 2) { for (long x = 0; x < X; x++) o[x] += u * in[(z * Y + y) * X + (x + i >= 0 && x + i < X ? x + i : at(x + i, X))]; continue; }
      const float *p = in + (axis ? z * Y + at(y + i, Y) : at(z + i, Z) * Y + y) * X; for (long x = 0; x < X; x++) o[x] += u * p[x]; } }
}

extern "C" {
// Which way the sheets face, on a grid of 4 voxels. n: [Z/4][Y/4][X/4][3], in z, y, x.
void normals(const uint8_t *V, long Z, long Y, long X, float air, float *n) {
  const int T = 64, N = T + 8; Kernel K = kernel(1.2); long cz = Z / 4, cy = Y / 4, cx = X / 4, S = cz * cy * cx;
  vector<vf> J(6, vf(S));
  #pragma omp parallel
  { vector<uint8_t> k((size_t)N * N * N); Slopes s(N, N); vf row(T);
    #pragma omp for collapse(3) schedule(dynamic)
    for (long tz = 0; tz < Z; tz += T) for (long ty = 0; ty < Y; ty += T) for (long tx = 0; tx < X; tx += T) {
      if (!tile(V, Z, Y, X, tz - 4, ty - 4, tx - 4, N, N, N, k.data())) continue;
      for (int z = 0; z < T; z++) { long c = (tz + z) / 4; if (c >= cz) break; s.read(k.data(), z, K, air, z == 0);
        for (int y = 0; y < T; y++) { long d = (ty + y) / 4; if (d >= cy) break; long I = (y + 4) * N + 4; const uint8_t *m = &k[(size_t)(z + 4) * N * N] + I; const float *a[3] = {&s.gz[I], &s.gy[I], &s.gx[I]}; static const int A[6] = {0, 1, 2, 0, 0, 1}, B[6] = {0, 1, 2, 1, 2, 2};
          for (int q = 0; q < 6; q++) { const float *u = a[A[q]], *v = a[B[q]]; float *o = &J[q][(c * cy + d) * cx + tx / 4]; for (int x = 0; x < T; x++) row[x] = m[x] ? u[x] * v[x] : 0; for (int x = 0; x < T / 4 && tx / 4 + x < cx; x++) o[x] += (row[4 * x] + row[4 * x + 1] + row[4 * x + 2] + row[4 * x + 3]) / 64; } } } } }
  vf t(S); for (auto &j : J) { blur(j.data(), t.data(), cz, cy, cx, 0, 1.5); blur(t.data(), j.data(), cz, cy, cx, 1, .8); blur(j.data(), t.data(), cz, cy, cx, 2, .8); j.swap(t); }
  #pragma omp parallel for schedule(static, 4096)
  for (long i = 0; i < S; i++) { double A = J[0][i], B = J[1][i], C = J[2][i], D = J[3][i], E = J[4][i], F = J[5][i]; float *o = n + 3 * i; if (A + B + C < 1) { o[0] = o[1] = 0; o[2] = 1; continue; }
    double a = .5 * atan2(2 * F, C - B), u0 = .02, u1 = sin(a), u2 = cos(a);
    for (int r = 0; r < 12; r++) { double v0 = A * u0 + D * u1 + E * u2, v1 = D * u0 + B * u1 + F * u2, v2 = E * u0 + F * u1 + C * u2, l = 1 / (sqrt(v0 * v0 + v1 * v1 + v2 * v2) + 1e-20); u0 = v0 * l; u1 = v1 * l; u2 = v2 * l; }
    o[0] = u0; o[1] = u1; o[2] = u2; }
}

// Which way the fibres run at every papyrus voxel: 127 round the roll, -127 along it. Slope energy pooled within the sheet, 12 voxels each way.
// The sheet's direction is the same for four voxels in a row, so those four are pooled together.
// edge: this many voxels all round, a multiple of 4, are left out, for whoever needs no answer there.
static int share(long n, int most) { long k = max(1L, (n + most - 1) / most); return int((n + k - 1) / k + 3) / 4 * 4; }  // even blocks, in whole cells
void fibres(const uint8_t *V, long Z, long Y, long X, const float *n, float air, int cut, int8_t *O, int edge) {
  const int P = 32, TZ = 128, T = 192, D = TZ + 2 * P, N = T + 2 * P, L = 12, step = 3, M = 4, G = P - L - 1; Kernel K = kernel(.8); long cz = Z / 4, cy = Y / 4, cx = X / 4;
  float w[9]; for (int i = -M; i <= M; i++) w[i + M] = exp(-2.f * (i * step) * (i * step) / (float)(L * L));
  struct Way { float a0, a1, a2, b1, b2; int a[9], b[9]; };
  #pragma omp parallel
  { vector<uint8_t> k((size_t)D * N * N); Slopes s(N, N); vf A((size_t)D * N * N), B(A.size()), A2(A.size()), B2(A.size()); const int C = N / 4; vector<Way> way((size_t)D / 4 * C * C); vf r[5]; for (auto &v : r) v.resize(N); const __m128i limit = _mm_set1_epi32(cut);
    auto pool = [&](const float *F, const float *H, const int *off, __m128 &u, __m128 &v) { u = v = _mm_setzero_ps(); for (int i = 0; i < 9; i++) { __m128 q = _mm_set1_ps(w[i]); u = _mm_fmadd_ps(q, _mm_loadu_ps(F + off[i]), u); v = _mm_fmadd_ps(q, _mm_loadu_ps(H + off[i]), v); } };
    auto papyrus = [&](long I) { int32_t four; memcpy(&four, &k[I], 4); return _mm_castsi128_ps(_mm_cmpgt_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(four)), limit)); };
    #pragma omp for collapse(3) schedule(dynamic)
    for (long tz = edge; tz < Z - edge; tz += TZ) for (long ty = edge; ty < Y - edge; ty += T) for (long tx = edge; tx < X - edge; tx += T) {
      bool any = false; for (long z = tz; z < min(tz + TZ, Z - edge) && !any; z += 8) for (long y = ty; y < min(ty + T, Y - edge) && !any; y += 4) for (long x = tx; x < min(tx + T, X - edge); x += 4) if (V[(z * Y + y) * X + x] > cut) { any = true; break; }
      if (!any) continue;
      tile(V, Z, Y, X, tz - P, ty - P, tx - P, D, N, N, k.data());
      for (int z = 0; z < D / 4; z++) for (int y = 0; y < C; y++) for (int x = 0; x < C; x++) { const float *m = n + ((held(tz / 4 + z - P / 4, cz) * cy + held(ty / 4 + y - P / 4, cy)) * cx + held(tx / 4 + x - P / 4, cx)) * 3; Way &q = way[(z * C + y) * C + x]; float l = 1 / sqrtf(1 - m[0] * m[0] + 1e-6f);
        q.a0 = (1 - m[0] * m[0]) * l; q.a1 = -m[0] * m[1] * l; q.a2 = -m[0] * m[2] * l; q.b1 = m[2] * q.a0 - m[0] * q.a2; q.b2 = m[0] * q.a1 - m[1] * q.a0;
        for (int i = -M; i <= M; i++) { float t = i * step; q.a[i + M] = (lrintf(t * q.a0) * N + lrintf(t * q.a1)) * N + lrintf(t * q.a2); q.b[i + M] = lrintf(t * q.b1) * N + lrintf(t * q.b2); } }
      for (int z = G; z < D - G; z++) { s.read(k.data(), z - 4, K, air, z == G);
        for (int y = 4; y < N - 4; y++) { const Way *q = &way[(z / 4 * C + y / 4) * C]; if (y % 4 == 0) for (int x = 0; x < N; x++) { const Way &v = q[x / 4]; r[0][x] = v.a0; r[1][x] = v.a1; r[2][x] = v.a2; r[3][x] = v.b1; r[4][x] = v.b2; }
          long I = (long)y * N; const uint8_t *m = &k[(size_t)z * N * N] + I; const float *gz = &s.gz[I], *gy = &s.gy[I], *gx = &s.gx[I]; float *a = &A[((long)z * N + y) * N], *b = &B[((long)z * N + y) * N];
          for (int x = 0; x < N; x++) { float u = gz[x] * r[0][x] + gy[x] * r[1][x] + gx[x] * r[2][x], v = gy[x] * r[3][x] + gx[x] * r[4][x]; bool on = m[x] > cut && x >= 4 && x < N - 4; a[x] = on ? u * u : 0; b[x] = on ? v * v : 0; } } }
      for (int z = P; z < D - P; z++) for (int y = G; y < N - G; y++) for (int c = G / 4; c <= (N - G) / 4; c++) { long I = ((long)z * N + y) * N + 4 * c; __m128 on = papyrus(I), u = _mm_setzero_ps(), v = u; if (_mm_movemask_ps(on)) pool(&A[I], &B[I], way[(z / 4 * C + y / 4) * C + c].a, u, v); _mm_storeu_ps(&A2[I], _mm_and_ps(u, on)); _mm_storeu_ps(&B2[I], _mm_and_ps(v, on)); }
      for (int z = P; z < D - P && tz + z - P < Z - edge; z++) for (int y = P; y < N - P && ty + y - P < Y - edge; y++) for (int c = P / 4; c < C - P / 4 && tx + 4 * c - P < X - edge; c++) { long I = ((long)z * N + y) * N + 4 * c; __m128 on = papyrus(I), u, v; int bits = _mm_movemask_ps(on); if (!bits) continue;
        pool(&A2[I], &B2[I], way[(z / 4 * C + y / 4) * C + c].b, u, v); alignas(16) int o[4]; _mm_store_si128((__m128i *)o, _mm_cvtps_epi32(_mm_mul_ps(_mm_set1_ps(127), _mm_div_ps(_mm_sub_ps(u, v), _mm_add_ps(_mm_add_ps(u, v), _mm_set1_ps(1e-3f))))));
        long at = ((tz + z - P) * Y + ty + y - P) * X + tx + 4 * c - P; for (int i = 0; i < 4; i++) if (bits >> i & 1) O[at + i] = o[i]; }
    } }
}

// Points along the crest of the round-the-roll layer: x y z, normal x y z, strength. At most one for each 4-voxel cell and side.
static vector<float> found;
long crests(const int8_t *q, long Z, long Y, long X, const float *n, float off, float least) {
  const int H = 32, T = 128, D = H + 4, N = T + 4, E = N + 8; long cz = Z / 4, cy = Y / 4, cx = X / 4, jobs = (Z + H - 1) / H, ny = (Y + T - 1) / T, nx = (X + T - 1) / T, C = T / 4; const double s = 1.2; float w[9]; { double t = 0; for (int i = -4; i <= 4; i++) t += exp(-.5 * i * i / s / s); for (int i = -4; i <= 4; i++) w[i + 4] = exp(-.5 * i * i / s / s) / t; }
  vector<vf> out(jobs * ny * nx); vector<vector<int>> many(out.size());
  #pragma omp parallel
  { vector<uint8_t> k((size_t)(D + 8) * E * E); vf a(E * E), b(E * E), F((size_t)D * N * N), best(C * C * 2), last((size_t)8 * C * C * 2 * 8);
    #pragma omp for collapse(3) schedule(dynamic)
    for (long j = 0; j < jobs; j++) for (long ty = 0; ty < ny; ty++) for (long tx = 0; tx < nx; tx++) {
      long z0 = j * H, y0 = ty * T, x0 = tx * T; if (!tile((const uint8_t *)q, Z, Y, X, z0 - 6, y0 - 6, x0 - 6, D + 8, E, E, k.data())) continue;
      for (int z = 0; z < D; z++) { fill(a.begin(), a.end(), 0); for (int i = 0; i < 9; i++) { const uint8_t *p = &k[(size_t)(z + i) * E * E]; float u = w[i]; for (int x = 0; x < E * E; x++) { int v = (int8_t)p[x]; a[x] += u * (v * (1 / 127.f) + (v ? off : 0.f)); } }
        for (int y = 0; y < N; y++) { float *o = &b[y * E]; memset(o, 0, 4 * E); for (int i = 0; i < 9; i++) { const float *p = &a[(y + i) * E]; float u = w[i]; for (int x = 0; x < E; x++) o[x] += u * p[x]; } float *f = &F[((long)z * N + y) * N]; memset(f, 0, 4 * N); for (int i = 0; i < 9; i++) { float u = w[i]; for (int x = 0; x < N; x++) f[x] += u * o[x + i]; } } }
      fill(last.begin(), last.end(), -1.f); bool any = false;
      for (int c = 0; c < H; c += 4) { fill(best.begin(), best.end(), -1.f);
        for (int z = c; z < c + 4 && z0 + z < Z; z++) for (int y = 0; y < T; y++) { if (y0 + y < 3 || y0 + y >= Y - 3) continue; for (int x4 = 0; x4 < C; x4++) {
          const float *f = &F[((long)(z + 2) * N + y + 2) * N + x4 * 4 + 2]; __m128 f4 = _mm_loadu_ps(f), on = _mm_cmpge_ps(f4, _mm_set1_ps(least)); if (!_mm_movemask_ps(on)) continue;
          const float *m = n + ((min((z0 + z) / 4, cz - 1) * cy + min((y0 + y) / 4, cy - 1)) * cx + min(x0 / 4 + x4, cx - 1)) * 3; __m128 v[2];
          for (int side = 0; side < 2; side++) { float t = side ? 1.5f : -1.5f, p[3] = {t * m[0], t * m[1], t * m[2]}, g[3] = {floorf(p[0]), floorf(p[1]), floorf(p[2])}, r[3] = {p[0] - g[0], p[1] - g[1], p[2] - g[2]}; const float *h = f + ((long)g[0] * N + (long)g[1]) * N + (long)g[2]; v[side] = _mm_setzero_ps();
            for (int i = 0; i < 8; i++) v[side] = _mm_fmadd_ps(_mm_set1_ps((i & 4 ? r[0] : 1 - r[0]) * (i & 2 ? r[1] : 1 - r[1]) * (i & 1 ? r[2] : 1 - r[2])), _mm_loadu_ps(h + ((i >> 2) * (long)N + (i >> 1 & 1)) * N + (i & 1)), v[side]); }
          int bits = _mm_movemask_ps(_mm_and_ps(on, _mm_and_ps(_mm_cmple_ps(v[0], f4), _mm_cmple_ps(v[1], f4)))); if (!bits) continue; alignas(16) float lo[4], hi[4]; _mm_store_ps(lo, v[0]); _mm_store_ps(hi, v[1]);
          for (int i = 0; i < 4; i++) if (bits >> i & 1) { int x = 4 * x4 + i; if (x0 + x < 3 || x0 + x >= X - 3) continue; float den = lo[i] + hi[i] - 2 * f[i], o = den > -1e-6f ? 0 : .5f * (lo[i] - hi[i]) / den * 1.5f; if (fabsf(o) > .8f) continue;
            int half = ((z + 6) % 4 - 1.5f) * m[0] + (y % 4 - 1.5f) * m[1] + (i - 1.5f) * m[2] > 0, cell = (y / 4 * C + x4) * 2 + half; if (!(f[i] > best[cell])) continue; best[cell] = f[i];
            float Zr = z0 + z + o * m[0]; int layer = (int)held((long)floorf((Zr - z0) / 4), 8); float *L = &last[((long)layer * C * C * 2 + cell) * 8]; if (f[i] < L[6]) continue; any = true; L[0] = x0 + x + o * m[2]; L[1] = y0 + y + o * m[1]; L[2] = Zr; L[3] = m[2]; L[4] = m[1]; L[5] = m[0]; L[6] = f[i]; } } } }
      if (!any) continue; auto &o = out[(j * ny + ty) * nx + tx]; auto &m = many[(j * ny + ty) * nx + tx]; m.assign(8 * C + 1, 0);
      for (int r = 0; r < 8 * C; r++) { m[r] = o.size(); for (int i = 0; i < 2 * C; i++) { float *L = &last[((long)r * 2 * C + i) * 8]; if (L[6] >= 0) o.insert(o.end(), L, L + 7); } } m[8 * C] = o.size();
    } }
  found.clear(); size_t total = 0; for (auto &o : out) total += o.size(); found.reserve(total);
  for (long j = 0; j < jobs; j++) for (int l = 0; l < 8; l++) for (long ty = 0; ty < ny; ty++) for (int r = 0; r < C; r++) for (long tx = 0; tx < nx; tx++) { long i = (j * ny + ty) * nx + tx; if (many[i].empty()) continue; int a = many[i][l * C + r], b = many[i][l * C + r + 1]; found.insert(found.end(), out[i].begin() + a, out[i].begin() + b); }
  return found.size() / 7;
}
// Marks papyrus that's more than `by` voxels, along every side, from any of the points: 127 there, 0 elsewhere.
void rest(const uint8_t *V, long Z, long Y, long X, const float *P, long n, int by, int cut, int8_t *O) {
  #pragma omp parallel for
  for (long i = 0; i < Z * Y * X; i++) O[i] = V[i] > cut ? 127 : 0;
  for (long i = 0; i < n; i++) { long z = held(lrintf(P[7 * i + 2]), Z), y = held(lrintf(P[7 * i + 1]), Y), x = held(lrintf(P[7 * i]), X), a = max(0L, x - by), b = min(X, x + by + 1);
    for (long u = max(0L, z - by); u < min(Z, z + by + 1); u++) for (long v = max(0L, y - by); v < min(Y, y + by + 1); v++) memset(O + (u * Y + v) * X + a, 0, b - a); }
}
void take(float *P) { memcpy(P, found.data(), 4 * found.size()); vector<float>().swap(found); }

// Joins points of one sheet into small patches (c, one number a point), then counts, for pairs of patches, the links along the sheet and the rays outward from one to the other.
static int root(int *p, int i) { while (p[i] != i) { p[i] = p[p[i]]; i = p[i]; } return i; }
typedef pair<int64_t, int> Tally;
static vector<Tally> links, rays;
static void tally(vector<vector<int64_t>> &parts, vector<Tally> &out) {
  size_t m = 0; for (auto &p : parts) m += p.size(); vector<int64_t> k; k.reserve(m); for (auto &p : parts) { k.insert(k.end(), p.begin(), p.end()); vector<int64_t>().swap(p); }
  __gnu_parallel::sort(k.begin(), k.end()); out.clear(); for (size_t i = 0; i < m;) { size_t j = i; while (j < m && k[j] == k[i]) j++; out.push_back({k[i], int(j - i)}); i = j; }
}
long patches(const float *P, long n, const int64_t *lo, const int64_t *size, int *c, int64_t *counts) {
  const float B = 12, off = .7f, alike = .9f; const int reach = 60; float g[3]; long G[3]; for (int k = 0; k < 3; k++) { float a = 1e30, b = -1e30; for (long i = 0; i < n; i++) a = min(a, P[7 * i + k]), b = max(b, P[7 * i + k]); g[k] = a - 1; G[k] = long((b - g[k]) / 4) + 2; }
  auto cell = [&](long i) { const float *p = P + 7 * i; return (long((p[2] - g[2]) / 4) * G[1] + long((p[1] - g[1]) / 4)) * G[0] + long((p[0] - g[0]) / 4); };
  long cells = G[0] * G[1] * G[2]; vector<int> start(cells + 1), item(n); { vector<int> of(n);
    #pragma omp parallel for
    for (long i = 0; i < n; i++) of[i] = cell(i);
    for (long i = 0; i < n; i++) start[of[i] + 1]++; for (long i = 0; i < cells; i++) start[i + 1] += start[i]; vector<int> at(start.begin(), start.end() - 1); for (long i = 0; i < n; i++) item[at[of[i]]++] = i; }
  struct Near { float x, y, z, nx, ny, nz; }; vector<Near> near(n);
  #pragma omp parallel for
  for (long s = 0; s < n; s++) memcpy(&near[s], P + 7 * (long)item[s], 24);
  // Points join only within a 12-voxel box, so layers of boxes can be worked apart.
  long l0 = long((g[2] + 1) / B), l1 = 0; vector<int> layer(n); for (long i = 0; i < n; i++) { layer[i] = int(P[7 * i + 2] / B); l0 = min(l0, (long)layer[i]); l1 = max(l1, (long)layer[i]); }
  vector<vector<int>> of(l1 - l0 + 1); for (long i = 0; i < n; i++) of[layer[i] - l0].push_back(i); vector<int> p(n); for (long i = 0; i < n; i++) p[i] = i;
  int W = omp_get_max_threads(); vector<vector<pair<int, int>>> link(of.size());
  #pragma omp parallel for schedule(dynamic)
  for (size_t l = 0; l < of.size(); l++) for (int i : of[l]) { const float *a = P + 7 * (long)i; long u = (a[2] - g[2]) / 4, v = (a[1] - g[1]) / 4, w = (a[0] - g[0]) / 4; int bx = a[0] / B, by = a[1] / B;
    for (long z = max(u - 1, 0L); z <= min(u + 1, G[2] - 1); z++) for (long y = max(v - 1, 0L); y <= min(v + 1, G[1] - 1); y++) { long r = (z * G[1] + y) * G[0]; for (int s = start[r + max(w - 1, 0L)], e = start[r + min(w + 1, G[0] - 1) + 1]; s < e; s++) { int j = item[s]; if (j <= i) continue; const Near &b = near[s];
      float dx = b.x - a[0], dy = b.y - a[1], dz = b.z - a[2]; if (dx * dx + dy * dy + dz * dz >= 50) continue; float d = a[3] * b.nx + a[4] * b.ny + a[5] * b.nz; if (d <= .8f) continue; float h = fabsf(.5f * (dx * (a[3] + b.nx) + dy * (a[4] + b.ny) + dz * (a[5] + b.nz))); if (h >= 1.2f) continue;
      if (h < off && d > alike && layer[j] == layer[i] && int(b.x / B) == bx && int(b.y / B) == by) { int q = root(p.data(), i), t = root(p.data(), j); if (q != t) p[max(q, t)] = min(q, t); } else link[l].push_back({i, j}); } } }
  long m = 0; for (long i = 0; i < n; i++) { int r = root(p.data(), i); p[i] = r; c[i] = r == i ? m++ : c[r]; }
  if (!counts) return m;  // only the patches are wanted
  vector<vector<int64_t>> part(W);
  #pragma omp parallel for schedule(dynamic)
  for (size_t l = 0; l < link.size(); l++) { auto &k = part[omp_get_thread_num()]; for (auto &e : link[l]) { int64_t a = c[e.first], b = c[e.second]; if (a != b) k.push_back(min(a, b) * m + max(a, b)); } vector<pair<int, int>>().swap(link[l]); }
  tally(part, links); part.assign(W, {});
  vector<int> mine(n);
  #pragma omp parallel for
  for (long s = 0; s < n; s++) mine[s] = c[item[s]];
  #pragma omp parallel for schedule(dynamic, 4096)
  for (long i = 0; i < n; i++) { const float *a = P + 7 * i; float nx = a[3], ny = a[4], nz = a[5]; int hit = -1, t;
    for (t = 1; t < reach; t++) { double x = a[0] + t * (double)nx, y = a[1] + t * (double)ny, z = a[2] + t * (double)nz; long k0 = z - lo[0] + .5, k1 = y - lo[1] + .5, k2 = x - lo[2] + .5; if (k0 < 0 || k1 < 0 || k2 < 0 || k0 >= size[0] || k1 >= size[1] || k2 >= size[2]) break; if (t < 3) continue;
      long u = (z - g[2]) / 4, v = (y - g[1]) / 4, w = (x - g[0]) / 4; float X = x, Yy = y, Zz = z, bd = 12;
      for (long q = max(u - 1, 0L); q <= min(u + 1, G[2] - 1); q++) { float ez = max(0.f, max(g[2] + 4 * q - Zz, Zz - g[2] - 4 * (q + 1))); for (long r = max(v - 1, 0L); r <= min(v + 1, G[1] - 1); r++) { float ey = max(0.f, max(g[1] + 4 * r - Yy, Yy - g[1] - 4 * (r + 1))); if (ez * ez + ey * ey >= 12.1f) continue; long o = (q * G[1] + r) * G[0], w0 = max(w - 1, 0L), w1 = min(w + 1, G[0] - 1); if (w0 > w1) continue;
        for (int s = start[o + w0], e = start[o + w1 + 1]; s < e; s++) { const Near &b = near[s]; float dx = b.x - X, dy = b.y - Yy, dz = b.z - Zz, d2 = dx * dx + dy * dy + dz * dz; if (d2 >= bd || mine[s] == c[i] || fabsf(dx * b.nx + dy * b.ny + dz * b.nz) >= .7f || nx * b.nx + ny * b.ny + nz * b.nz <= .5f) continue; bd = d2; hit = mine[s]; } } }
      if (hit >= 0) break; }
    if (hit >= 0 && t >= 6) part[omp_get_thread_num()].push_back((int64_t)c[i] * m + hit); }
  tally(part, rays); counts[0] = links.size(); counts[1] = rays.size(); return m;
}
void pairs(int64_t *lk, int *ln, int64_t *rk, int *rn) { for (size_t i = 0; i < links.size(); i++) lk[i] = links[i].first, ln[i] = links[i].second; for (size_t i = 0; i < rays.size(); i++) rk[i] = rays[i].first, rn[i] = rays[i].second; vector<Tally>().swap(links); vector<Tally>().swap(rays); }
}
