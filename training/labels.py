"""Published wraps of three well-unrolled scrolls (none a Grand Prize scroll) as nodes with a whole turn number n per sheet.
PHerc0172 and PHerc0139: one mesh per wrap. PHerc1667: one strip 26 turns long. Coordinates end up in the frame of the volume used, at about 8-10 um."""
import io, json, os, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests, tifffile

B = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
NEW, OLD = 'masked.zarr', ''
SCROLLS = {
    'PHerc0172': [dict(mesh='20241024131838-7.91um', vol='20241024131838-7.910um-53keV-masked.zarr/0', scale=1.0, wraps=[(52, 95)])],
    'PHerc0139': [dict(mesh='20250728140407-9.362um', vol='20250728140407-9.362um-1.2m-113keV-masked.zarr/0', scale=1.0, wraps=[(23, 34), (51, 59)]),
                  dict(mesh='20251107135911-9.362um', vol='20251107135911-9.362um-1.2m-113keV-pag50-masked.zarr/0', scale=1.0, wraps=[(23, 34), (51, 59)]),
                  dict(mesh='20260102150214-2.399um', vol='20260102150214-2.399um-0.2m-78keV-masked.zarr/2', scale=.25, wraps=[(23, 34), (51, 59)])],
    'PHerc1667': [dict(mesh='20251217075048-2.399um', vol='20251217075048-2.399um-0.2m-78keV-masked.zarr/2', scale=.25, strip='20260612121456-w011')]}
S = requests.Session()

def ls(p):
    t = S.get(B, params={'list-type': 2, 'delimiter': '/', 'max-keys': 1000, 'prefix': p}, timeout=60).text
    return re.findall(r'<CommonPrefixes><Prefix>([^<]+)', t)

def fetch(seg, tag):
    m = sorted((x for x in ls(seg + 'mesh/') if re.search(f'-on-{re.escape(tag)}(-t2)?\\.tifxyz/', x)), key=len)
    if not m: return None
    r = [S.get(B + m[-1] + c + '.tif', timeout=180) for c in 'xyz']
    return np.stack([tifffile.imread(io.BytesIO(q.content)).astype('f4') for q in r], -1)

def axis(P, k):
    z = P[..., 2]; e = np.linspace(z[k].min(), z[k].max(), 15); A = []
    for a, b in zip(e[:-1], e[1:]):
        q = P[k & (z >= a) & (z < b)]
        if len(q) > 50: A.append(((a + b) / 2, (q[:, 0].min() + q[:, 0].max()) / 2, (q[:, 1].min() + q[:, 1].max()) / 2))
    return np.array(A)

def angle(P, A): return np.arctan2(P[..., 1] - np.interp(P[..., 2], A[:, 0], A[:, 2]), P[..., 0] - np.interp(P[..., 2], A[:, 0], A[:, 1])) / (2 * np.pi)

def unroll_angle(P, k, A):
    "angle in turns, continuous over the mesh: along each row, then rows tied to each other"
    t = angle(P, A); T = np.full(k.shape, np.nan); rows = np.nonzero(k.sum(1) > 10)[0]; mid = rows[len(rows) // 2]
    for r in rows: c = np.nonzero(k[r])[0]; T[r, c] = np.unwrap(t[r, c], period=1)
    for seq in (rows[rows >= mid], rows[rows <= mid][::-1]):
        prev = T[mid].copy()
        for r in seq[1:]:
            d = T[r] - prev; g = np.isfinite(d)
            if g.any(): T[r] -= np.round(np.median(d[g]))
            prev = np.where(np.isfinite(T[r]), T[r], prev)
    return T

def grids(scroll, which, cache='out/labels'):
    "list of meshes: P (rows, cols, 3 xyz; nan where empty), T unwrapped angle in turns, w wrap number, g group; and the roll's axis"
    f = f'{cache}/{scroll}_{which}.npz'
    if not os.path.exists(f):
        os.makedirs(cache, exist_ok=True); v = SCROLLS[scroll][which]; segs = [s for s in ls(scroll + '/segments/') if re.search(r'-w\d+', s)]; num = lambda s: int(re.search(r'-w(\d+)', s)[1])
        if 'strip' in v:
            M = [(0, 0, fetch(next(s for s in segs if v['strip'] in s), v['mesh']))]; inner = fetch(next(s for s in segs if '-w011_20260108140509268_flatboi/' in s), v['mesh'])
        else:
            J = [(g, num(s), s) for g, (a, b) in enumerate(v['wraps']) for s in segs if a <= num(s) <= b]
            with ThreadPoolExecutor(8) as ex: got = list(ex.map(lambda j: fetch(j[2], v['mesh']), J))
            M = [(g, w, P) for (g, w, _), P in zip(J, got) if P is not None]; inner = min(M, key=lambda m: m[1])[2]
        A = axis(inner * v['scale'], inner[..., 2] > 0); o = dict(A=A, w=np.array([m[1] for m in M]), g=np.array([m[0] for m in M]))
        for i, (_, _, P) in enumerate(M):
            k = P[..., 2] > 0; P = P * v['scale']; T = unroll_angle(P, k, A); P[~np.isfinite(T)] = np.nan; o[f'P{i}'] = P.astype('f4'); o[f'T{i}'] = T.astype('f4')
        np.savez(f + '.tmp.npz', **o); os.replace(f + '.tmp.npz', f)
    d = np.load(f); return [(d[f'P{i}'], d[f'T{i}'], int(w), int(g)) for i, (w, g) in enumerate(zip(d['w'], d['g']))], d['A']

def points(G, lo, hi, step=3.):
    "surface points inside a box (xyz), refined to about `step` voxels: P, normal, T, w, g"
    lo, hi = np.asarray(lo, 'f4'), np.asarray(hi, 'f4'); out = []
    for P, T, w, g in G:
        c = P[:-1, :-1]; r, q = np.nonzero(((c > lo - 25) & (c < hi + 25)).all(-1))
        if not len(r): continue
        C = np.stack([P[r, q], P[r + 1, q], P[r, q + 1], P[r + 1, q + 1]], 1); U = np.stack([T[r, q], T[r + 1, q], T[r, q + 1], T[r + 1, q + 1]], 1); k = np.isfinite(C).all((1, 2)) & (np.ptp(U, axis=1) < .2); C, U = C[k], U[k]
        if not len(C): continue
        n = np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; m = max(1, int(np.ceil(np.median(np.linalg.norm(C[:, 2] - C[:, 0], axis=1)) / step))); f = (np.arange(m) + .5) / m
        W = np.array([[(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b] for a in f for b in f], 'f4'); X = np.einsum('kc,ncd->nkd', W, C).reshape(-1, 3); V = (U @ W.T).ravel(); n = np.repeat(n, len(W), 0); k = ((X >= lo) & (X < hi)).all(1)
        out.append((X[k], n[k].astype('f4'), V[k], np.full(k.sum(), w, 'i4'), np.full(k.sum(), g, 'i4')))
    return [np.concatenate(v) for v in zip(*out)] if out else None

if __name__ == '__main__':
    import sys
    for sc in SCROLLS:
        for i in range(len(SCROLLS[sc])):
            if len(sys.argv) > 1 and f'{sc}_{i}' not in sys.argv[1:]: continue
            G, A = grids(sc, i); print(sc, i, 'meshes', len(G), 'nodes', sum(np.isfinite(t).sum() for _, t, _, _ in G), 'T', [(w, float(np.nanmin(t).round(2)), float(np.nanmax(t).round(2))) for _, t, w, _ in G][::9], flush=True)
