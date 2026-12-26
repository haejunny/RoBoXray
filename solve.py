# python solve.py examples/rocky [PART ...]
import sys, time
from pathlib import Path
import numpy as np, yaml
from roboxray import fea
from roboxray.stress import Robot

root = Path(sys.argv[1])
cfg = yaml.safe_load(open(root / 'config.yaml'))
bot = Robot(root / 'robot.urdf')
(root / 'results').mkdir(exist_ok=True)

for name in sys.argv[2:] or cfg['parts']:
    p, t = cfg['parts'][name], time.time()
    tips = [bot.tips(l, name, p['loaded']) for l in p['links']]
    assert np.allclose(tips, tips[0], atol=1e-3), f'{name}: left/right load points differ'
    r = fea.solve(root / 'step' / f'{name}.step', p, cfg['material'], tips[0])
    np.savez_compressed(root / 'results' / f'{name}.npz', **r)
    print(f"{name:14s} {len(r['verts'])} surface nodes, {time.time() - t:.0f} s", flush=True)
