import gmsh, numpy as np, pytest
from roboxray import fea
from roboxray.stress import mises


@pytest.mark.parametrize('h, infill', [(10, 1), (20, 0.4)])
def test_cantilever(tmp_path, h, infill):
    L, wall = 120, 2.4
    f = str(tmp_path / 'beam.step')
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    gmsh.model.occ.addBox(0, 0, 0, L, h, h)
    gmsh.model.occ.synchronize()
    gmsh.write(f)
    gmsh.finalize()
    p = dict(fixed=dict(axis='x', plane=0), loaded=[dict(axis='x', plane=L)], mesh=[1.8, 1.8])
    r = fea.solve(f, p, dict(E=2600, nu=0.35, wall=wall, infill=infill), [np.array([L, h/2, h/2])])

    I = (h**4 - (1 - infill**2) * (h - 2*wall)**4) / 12  # stiff shell, soft core
    v = r['verts']
    top = (abs(v[:, 0] - L/2) < 8) & (v[:, 2] > h - 1e-4) & (abs(v[:, 1] - h/2) < 3)
    vm = mises(r['basis'][top].astype(float))
    np.testing.assert_allclose(vm[:, 2], (L - v[top, 0]) * h/2 / I, rtol=0.05)
    np.testing.assert_allclose(vm[:, 4], 1000 * h/2 / I, rtol=0.05)
