// Joins patches into sheets, strongest evidence first, keeping count of the whole turns between them.
// A link says two patches are one sheet, some whole turns apart. A ray says one patch lies outside the other.
// Links join clusters unless a stronger ray forbids it.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>
using namespace std;

static vector<int> parent, ahead;  // turn[i] = turn[parent[i]] + ahead[i]

// The root of i's cluster, and how far i is ahead of it. Shortens the path on the way.
static int find(int i, int &o) {
  int r = i, s = 0;
  while (parent[r] != r) {
    s += ahead[r];
    r = parent[r];
  }
  o = s;
  int c = i, acc = s;
  while (parent[c] != c) {
    int n = parent[c], p = ahead[c];
    parent[c] = r;
    ahead[c] = acc;
    acc -= p;
    c = n;
  }
  return r;
}

// n patches of `size` points; m pieces of evidence between patches a and b, each of weight w: b is k turns past a,
// or at least k past it if `ray` is set. Evidence weaker than wmin is left out, and no cluster grows past cap points.
// Gives each patch's root and its turns ahead of it, and in st how many links joined, were forbidden,
// agreed and disagreed within a cluster, and were stopped by the cap. Returns the number that joined.
extern "C" int64_t mws(int64_t n, int64_t m, const int *a, const int *b, const int *k, const int8_t *ray, const float *w,
                       float wmin, int cap, const int *size, int *root, int *off, int64_t *st) {
  parent.resize(n);
  ahead.assign(n, 0);
  iota(parent.begin(), parent.end(), 0);
  vector<int64_t> sz(size, size + n);
  vector<vector<int>> rays(n);  // the rays out of each cluster that haven't yet fallen inside one
  vector<int64_t> o(m);
  iota(o.begin(), o.end(), 0);
  sort(o.begin(), o.end(), [&](int64_t i, int64_t j) { return w[i] > w[j] || (w[i] == w[j] && i < j); });
  int64_t ok = 0, rej = 0, in_ok = 0, in_bad = 0, capd = 0;
  for (int64_t t = 0; t < m; t++) {
    int64_t e = o[t];
    if (w[e] < wmin) break;
    int pa, pb;
    int A = find(a[e], pa), B = find(b[e], pb);
    if (ray[e]) {
      if (A != B) {
        rays[A].push_back(e);
        rays[B].push_back(e);
      }
      continue;
    }
    if (A == B) {
      (pb - pa == k[e]) ? in_ok++ : in_bad++;
      continue;
    }
    if (sz[A] + sz[B] > cap) {
      capd++;
      continue;
    }
    int d = k[e] - pb + pa;  // how far B's root would be ahead of A's
    auto &L = rays[A].size() < rays[B].size() ? rays[A] : rays[B];
    bool bad = false;
    size_t v = 0;
    for (size_t q = 0; q < L.size(); q++) {
      int f = L[q];
      int qa, qb;
      int F = find(a[f], qa), G = find(b[f], qb);
      if (F == G) continue;
      L[v++] = f;
      int r;
      if (F == A && G == B) r = d + qb - qa;
      else if (F == B && G == A) r = -d + qb - qa;
      else continue;
      if (r < k[f]) {
        bad = true;
        for (q++; q < L.size(); q++) L[v++] = L[q];
        break;
      }
    }
    L.resize(v);
    if (bad) {
      rej++;
      continue;
    }
    ok++;
    if (rays[A].size() < rays[B].size()) {  // the one with fewer rays goes into the other
      swap(A, B);
      d = -d;
    }
    parent[B] = A;
    ahead[B] = d;
    sz[A] += sz[B];
    rays[A].insert(rays[A].end(), rays[B].begin(), rays[B].end());
    vector<int>().swap(rays[B]);
  }
  for (int64_t i = 0; i < n; i++) {
    int p;
    root[i] = find(i, p);
    off[i] = p;
  }
  st[0] = ok;
  st[1] = rej;
  st[2] = in_ok;
  st[3] = in_bad;
  st[4] = capd;
  return ok;
}
