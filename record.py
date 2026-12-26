# Isaac Lab -> gait_log.npz
import numpy as np
from isaaclab.sim import find_first_matching_prim
from pxr import Usd, UsdPhysics

AXIS = {'X': [1, 0, 0, 0], 'Y': [.5**.5, 0, 0, .5**.5], 'Z': [.5**.5, 0, -.5**.5, 0]}  # PhysX joints turn about X
INV = np.array([1, -1, -1, -1])


def turn(q, v):  # wxyz
    t = 2 * np.cross(q[..., 1:], v)
    return v + q[..., :1] * t + np.cross(q[..., 1:], t)


class Recorder:
    def __init__(self, env):
        self.env, self.rows = env.unwrapped, []
        self.robot = self.env.scene['robot']
        update = self.env.scene.update

        def step(dt):  # called every physics step
            update(dt)
            d = self.robot.data
            w = self.robot.root_physx_view.get_link_incoming_joint_force()
            self.rows.append([np.array(x[0].cpu()) for x in (d.body_pos_w, d.body_quat_w, d.body_com_lin_vel_w, w)])
        self.env.scene.update = step

    def save(self, path):
        pos, q, vel, raw = (np.array(r) for r in zip(*self.rows))
        names, dt = self.robot.body_names, self.env.physics_dt
        child, parent, local, axis = [], [], [], []
        for p in Usd.PrimRange(find_first_matching_prim(self.robot.cfg.prim_path)):
            if p.IsA(UsdPhysics.Joint):
                j = UsdPhysics.Joint(p)
                parent.append(names.index(j.GetBody0Rel().GetTargets()[0].name))
                child.append(names.index(j.GetBody1Rel().GetTargets()[0].name))
                r = j.GetLocalRot1Attr().Get()
                local.append([r.real, *r.imaginary])
                axis.append(AXIS[p.GetAttribute('physics:axis').Get() or 'X'])

        # The docs disagree on the wrench frame and sign, so keep the pair that balances F = ma on every link
        w = raw[:, child].reshape(len(raw), -1, 2, 3)
        qc, qp = q[:, child, None], q[:, parent, None]
        frames = {'link': w,
                  'joint': turn(np.array(local)[:, None], turn(np.array(axis)[:, None], w)),
                  'parent': turn(qc * INV, turn(qp, w))}
        mass = np.array(self.robot.root_physx_view.get_masses()[0].cpu())[:, None]
        ma = mass * (np.diff(vel, axis=0) / dt - self.env.cfg.sim.gravity)

        def error(w):  # median, so the few links touching the ground don't count
            F = turn(qc[:, :, 0], w[:, :, 0])
            net = np.zeros_like(pos)
            net[:, child] = F
            np.subtract.at(net, (slice(None), parent), F)
            return np.median(np.linalg.norm(net[1:] - ma, axis=-1))

        err, name, sign = min((error(s * w), k, s) for k, w in frames.items() for s in (1, -1))
        wrench = np.zeros_like(raw)
        wrench[:, child] = sign * frames[name].reshape(len(raw), -1, 6)
        np.savez_compressed(path, time=np.arange(1, len(pos) + 1) * dt, dt=dt, body_names=names, body_pos_w=pos,
                            body_quat_w=q, joint_wrench_link=wrench)
        print(f'{path}: {len(pos)} frames, {name} frame, off balance by {err:.2f} N')
