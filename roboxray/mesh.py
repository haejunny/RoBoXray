import numpy as np


def read_stl(path):
    raw = np.fromfile(path, 'u1')[84:].reshape(-1, 50)[:, 12:48].copy().view('<f4').reshape(-1, 3)
    v, t = np.unique(raw, axis=0, return_inverse=True)
    if np.ptp(v, axis=0).max() > 2: v = v / 1000  # mm
    return clean(v, t.reshape(-1, 3))


def normals(v, t):
    return np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])


def clean(v, t):
    return v, t[(normals(v, t)**2).sum(1) > 0]


def crease(v, t, deg=40):
    # smooth normals, but split vertices along sharp edges
    fn = normals(v, t)
    u = fn / np.linalg.norm(fn, axis=1)[:, None]
    vid, face = t.ravel(), np.repeat(np.arange(len(t)), 3)
    order = np.argsort(vid, kind='stable')
    cnt = np.bincount(vid, minlength=len(v))
    first = np.cumsum(cnt) - cnt
    a = np.repeat(np.arange(len(vid)), cnt[vid])
    k = np.arange(len(a)) - np.repeat(np.cumsum(cnt[vid]) - cnt[vid], cnt[vid])
    b = face[order[first[vid[a]] + k]]
    ok = (u[face[a]] * u[b]).sum(1) > np.cos(np.radians(deg))
    n = np.zeros((len(vid), 3))
    np.add.at(n, a[ok], fn[b[ok]])
    n = np.round(n / np.linalg.norm(n, axis=1)[:, None], 2)
    _, i, idx = np.unique(np.c_[vid, n], axis=0, return_index=True, return_inverse=True)
    return vid[i], n[i], idx.ravel()


def outline(v, t, deg=40):
    # line segments where two faces meet at an angle
    u = normals(v, t)
    u /= np.linalg.norm(u, axis=1)[:, None]
    e = np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    f = np.repeat(np.arange(len(t)), 3)
    o = np.lexsort(e.T)
    e, f = e[o], f[o]
    i = np.flatnonzero((e[1:] == e[:-1]).all(1))
    i = i[(u[f[i]] * u[f[i + 1]]).sum(1) < np.cos(np.radians(deg))]
    return v[e[i]].reshape(-1, 3)
