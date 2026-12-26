import gmsh
import numpy as np
from pypardiso import PyPardisoSolver
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

EDGES = [(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)]  # gmsh tet10 midside nodes
GP = np.full((4, 4), 0.1381966011250105) + np.eye(4) * 0.4472135954999579


def pick(sel):
    ax = 'xyz'.index(sel.get('axis', 'z'))
    out = []
    for d, t in gmsh.model.getEntities(2):
        kind = gmsh.model.getType(d, t)
        c = np.array(gmsh.model.occ.getCenterOfMass(d, t))
        bb = np.array(gmsh.model.getBoundingBox(d, t))
        size = np.delete(bb[3:] - bb[:3], ax)
        if 'plane' in sel:
            if kind == 'Plane' and bb[ax + 3] - bb[ax] < 1e-3 and abs(c[ax] - sel['plane']) < 1e-3:
                out.append(t)
            continue
        if 'center' in sel and abs(np.linalg.norm(np.delete(c, ax) - sel['center']) - sel['bolt_circle']) > 0.1:
            continue
        r = {'Cylinder': sel['hole_r'], 'Plane': sel.get('seat_r', 0)}.get(kind, 0)
        if r and np.allclose(size, 2 * r, atol=0.05):
            out.append(t)
    assert out, f'no faces for {sel}'
    return out


def face_nodes(tags):
    # uniform pressure on a tri6 ends up on the midside nodes only
    w = {}
    for t in tags:
        tri = gmsh.model.mesh.getElementsByType(9, t)[1].reshape(-1, 6)
        for n in tri:
            p = [gmsh.model.mesh.getNode(i)[0] for i in n[:3]]
            a = np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) / 6
            for i in n[:3]: w.setdefault(int(i), 0)
            for i in n[3:]: w[int(i)] = w.get(int(i), 0) + a
    ids = sorted(w)
    return ids, np.array([w[i] for i in ids])


def unit_loads(x, w, origin):
    # spread 1 N and 1 N*m over the nodes, moments about origin
    w = w / w.sum()
    c = w @ x
    r = x - c
    J = np.eye(3) * (w @ (r**2).sum(1)) - (r * w[:, None]).T @ r
    out = []
    for e in np.eye(6):
        F, T = e[:3], 1000 * e[3:] - np.cross(c - origin, e[:3])
        out.append(w[:, None] * (F + np.cross(np.linalg.solve(J, T), r)))
    return np.array(out)


def mesh(step, part):
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    gmsh.model.occ.importShapes(str(step))
    gmsh.model.occ.synchronize()
    fix, load = pick(part['fixed']), [pick(s) for s in part['loaded']]
    gmsh.option.setNumber('Mesh.MeshSizeMin', part['mesh'][0])
    gmsh.option.setNumber('Mesh.MeshSizeMax', part['mesh'][1])
    gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 10)
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.optimize('Netgen')
    gmsh.model.mesh.setOrder(2)
    gmsh.model.mesh.optimize('HighOrder')

    ids, x, _ = gmsh.model.mesh.getNodes()
    tet = gmsh.model.mesh.getElementsByType(11)[1].reshape(-1, 10)
    tri = gmsh.model.mesh.getElementsByType(9)[1].reshape(-1, 6)[:, :3]
    fix = face_nodes(fix)[0]
    load = [face_nodes(l) for l in load]
    gmsh.finalize()

    used = np.unique(tet)
    row = np.zeros(int(ids.max()) + 1, int)
    row[used] = np.arange(len(used))
    pos = np.zeros((len(row), 3))
    pos[ids.astype(int)] = x.reshape(-1, 3)
    return pos[used], row[tet], row[tri], row[fix], [(row[n], w) for n, w in load]


def strain_mats(x):
    # B matrix and volume weight at the 4 gauss points, x: (elem, 10, 3)
    dL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1.]])
    for L in GP:
        dN = np.vstack([(4 * L - 1)[:, None] * dL, [4 * (L[a] * dL[b] + L[b] * dL[a]) for a, b in EDGES]])
        J = np.einsum('eni,nj->eij', x, dN)
        g = np.einsum('nj,eji->eni', dN, np.linalg.inv(J))
        B = np.zeros((len(x), 6, 30))
        for i in range(3): B[:, i, i::3] = g[..., i]
        for r, (i, j) in enumerate([(0, 1), (1, 2), (2, 0)], 3):
            B[:, r, i::3], B[:, r, j::3] = g[..., j], g[..., i]
        yield B, np.linalg.det(J) / 24


def stiffness(x, tet, tri, mat):
    # relative stiffness at each gauss point: solid within the wall, infill^2 (open foam) deeper in
    s = np.ones((len(tet), 4))
    if mat.get('infill', 1) < 1:
        a, b = np.array([(i, j) for i in range(9) for j in range(9 - i)]).T / 8
        skin = np.einsum('kn,tni->tki', np.c_[a, b, 1 - a - b], x[tri]).reshape(-1, 3)
        for g, L in enumerate(GP):
            N = np.r_[L * (2 * L - 1), [4 * L[i] * L[j] for i, j in EDGES]]
            depth = cKDTree(skin).query(np.einsum('n,eni->ei', N, x[tet]))[0]
            s[depth > mat['wall'], g] = mat['infill']**2
    return s


def solve(step, part, mat, tips):
    x, tet, tri, fix, load = mesh(step, part)
    rel = stiffness(x, tet, tri, mat)
    E, nu = mat['E'], mat['nu']
    D = np.diag([1 - 2 * nu] * 3 + [(1 - 2 * nu) / 2] * 3)
    D[:3, :3] += nu
    D *= E / (1 + nu) / (1 - 2 * nu)

    n = 3 * len(x)
    dof = (3 * tet[..., None] + np.arange(3)).reshape(len(tet), 30)
    free = np.ones(n, bool)
    free[(3 * fix[:, None] + np.arange(3)).ravel()] = False
    num = np.where(free, np.cumsum(free) - 1, -1)

    K = 0
    for s in np.array_split(np.arange(len(tet)), len(tet) // 8000 + 1):
        Ke = sum(np.einsum('eki,kl,elj,e->eij', B, D, B, v * rel[s, g], optimize=True)
                 for g, (B, v) in enumerate(strain_mats(x[tet[s]])))
        i, j = np.repeat(num[dof[s]], 30, 1).ravel(), np.tile(num[dof[s]], 30).ravel()
        up = (i >= 0) & (j >= i)
        K = K + coo_matrix((Ke.ravel()[up], (i[up], j[up])), (free.sum(),) * 2).tocsr()

    f = np.zeros((n, 6 * len(load)))
    for l, (nodes, w) in enumerate(load):
        u = unit_loads(x[nodes], w, tips[l])
        for d in range(3): f[3 * nodes + d, 6*l:6*l + 6] = u[..., d].T
    u = np.zeros_like(f)
    ps = PyPardisoSolver(mtype=2)
    u[free] = ps.solve(K, f[free])
    ps.free_memory()

    # gauss point strain -> corner nodes, averaged over elements. The surface is always solid wall.
    surf, idx = np.unique(tri, return_inverse=True)
    eps, cnt = np.zeros((len(x), 6, f.shape[1])), np.zeros(len(x))
    out = np.linalg.inv(GP)
    for s in np.array_split(np.arange(len(tet)), len(tet) // 8000 + 1):
        g = np.array([B @ u[dof[s]] for B, _ in strain_mats(x[tet[s]])])
        for c in range(4): np.add.at(eps, tet[s, c], np.tensordot(out[c], g, 1))
        np.add.at(cnt, tet[s, :4].ravel(), 1)
    sig = D @ (eps[surf] / cnt[surf, None, None])
    return dict(verts=x[surf].astype('f4'), tris=idx.reshape(-1, 3).astype('u4'),
                basis=sig.transpose(0, 2, 1).astype('f2'))  # node, case, xx yy zz xy yz zx
