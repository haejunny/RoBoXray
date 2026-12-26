import xml.etree.ElementTree as ET
import numpy as np


def rot(rpy):
    (a, b, c), (d, e, f) = np.cos(rpy), np.sin(rpy)
    return np.array([[c*b, c*e*d - f*a, c*e*a + f*d],
                     [f*b, f*e*d + c*a, f*e*a - c*d],
                     [-e, b*d, b*a]])


def quat(q):  # wxyz, (..., 4) -> (..., 3, 3)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y),
                     2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x),
                     2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)], -1).reshape(*q.shape[:-1], 3, 3)


def pose(el):
    o = el.find('origin')
    v = lambda k: np.array(o.get(k, '0 0 0').split(), float)
    return rot(v('rpy')), v('xyz')


class Robot:
    def __init__(self, urdf):
        root = ET.parse(urdf).getroot()
        self.vis, self.child, self.joint = {}, {}, {}
        for l in root.iter('link'):
            for v in l.findall('visual'):
                mesh = v.find('geometry/mesh').get('filename').split('/')[-1][:-4]
                self.vis.setdefault(l.get('name'), []).append((mesh, *pose(v)))
        for j in root.iter('joint'):
            if j.get('type') != 'fixed':
                c = j.find('child').get('link')
                self.child[j.find('parent').get('link')] = c
                self.joint[c] = pose(j)[1]

    def part_pose(self, link, mesh):
        return next((R, t) for m, R, t in self.vis[link] if m == mesh)

    def tips(self, link, mesh, loaded):
        # where each load acts, part frame, mm
        R, t = self.part_pose(link, mesh)
        return [np.array(l['at'], float) if 'at' in l else
                R.T @ (self.joint[l.get('child', self.child.get(link))] - t) * 1000 for l in loaded]


def loads(log, bot, link, mesh, loaded):
    # N and N*m at each tip, part frame
    names = list(log['body_names'])
    R, t = bot.part_pose(link, mesh)
    wrench = lambda l: np.split(log['joint_wrench_link'][:, names.index(l)].astype(float), 2, axis=1)
    out = []
    for l, tip in zip(loaded, bot.tips(link, mesh, loaded)):
        if 'child' in l:
            Q = quat(log['body_quat_w'].astype(float))
            C = np.swapaxes(Q[:, names.index(link)], 1, 2) @ Q[:, names.index(l['child'])]
            F, T = (np.einsum('tij,tj->ti', C, v) for v in wrench(l['child']))
        else:  # same load seen from the parent side, puts the link's own inertia at the tip
            F, T = wrench(link)
            T = T - np.cross(R @ tip / 1000 + t, F)
        out += [-F @ R, -T @ R]
    return np.hstack(out)


def mises(s):
    x, y, z, xy, yz, zx = np.moveaxis(s, -1, 0)
    return np.sqrt(((x-y)**2 + (y-z)**2 + (z-x)**2) / 2 + 3*(xy**2 + yz**2 + zx**2))


class Stress:
    # vm^2 is quadratic in the load, so one matrix product gives every node
    def __init__(self, basis):
        x, y, z, xy, yz, zx = np.moveaxis(basis.astype(float), -1, 0)
        s = np.stack([(x - y) / 2**.5, (y - z) / 2**.5, (z - x) / 2**.5, 3**.5 * xy, 3**.5 * yz, 3**.5 * zx])
        self.i, self.j = np.triu_indices(basis.shape[1])
        q = (s[..., self.i] * s[..., self.j]).sum(0) * np.where(self.i == self.j, 1, 2)
        self.scale = np.abs(q).max(0)
        self.Q = (q / self.scale).astype('f4')

    def __call__(self, W):  # (case,) or (time, case) -> (node,) or (time, node)
        w = (W[..., self.i] * W[..., self.j] * self.scale).astype('f4')
        return np.sqrt(np.maximum(w @ self.Q.T, 0))

    def history(self, W):
        # 99th percentile over the part (the max sits in sharp corners and never converges), worst per node
        t, n, k = [], 0, int(len(self.Q) * 0.99)
        for w in np.array_split(W, len(W) // 100 + 1):
            vm = self(w)
            n = np.maximum(n, vm.max(0))
            t.append(np.partition(vm, k, axis=1)[:, k])
        return np.concatenate(t), n
