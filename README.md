<h1 align="center">RoBoXray</h1>

<p align="center">See the stress in your robot's printed parts while it walks.</p>

<p align="center">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-black"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12+-black">
  <img alt="OpenGL 3.3" src="https://img.shields.io/badge/OpenGL-3.3-black">
</p>

<p align="center"><img alt="Rocky walking, colored by stress" src="examples/rocky/preview.gif"></p>

RoBoXray takes a walk recorded in simulation and colors every 3D-printed link by its von Mises stress, frame by frame.
Use it to find parts that are thicker than they need to be, and parts that are about to snap.

It was written for Rocky, a 5.8 kg biped with PLA legs. Rocky is included as the example.

## Quick start

```
pip install -r requirements.txt
python view.py examples/rocky
```

Rocky is already solved, so this opens right away.

| Input | |
|---|---|
| Left drag, wheel | orbit, zoom |
| Space | play / pause |
| Left, Right | step one frame |
| Drag the strips | scrub through the walk |

There are three views. *Live stress* is the current frame. *Worst of walk* is the highest stress each point saw over the
whole recording. *Safety factor* is the material strength divided by that.

![Safety factor](examples/rocky/safety.png)

On Rocky's right thigh, 37% of the surface never gets past 2.5 MPa while 23% goes over 10, mostly around the knee
actuator.

Each strip at the bottom is one link over time. The number next to it is the 99th percentile over the part, in MPa.

## Using your own robot

Copy `examples/rocky` and replace the files:

```
my_robot/
  robot.urdf       where each part sits
  meshes/*.stl     every part in the URDF
  step/*.step      parts to solve, in the same frame as their STL
  config.yaml      material, and which bolt holes are fixed or loaded
  gait_log.npz     the recorded walk
```

Then solve it once. This takes 20 to 50 s per part.

```
pip install -r requirements-solve.txt
python solve.py my_robot              # every part
python solve.py my_robot FOOT_T_L     # just one
```

Bolt holes are picked by size and position in the part's own frame, in mm:

```yaml
THIGH_T_L140:
  links: [L_LINK2_HFE, R_LINK2_HFE]
  mesh: [1, 5]      # min and max element size
  fixed: {center: [0, 0], bolt_circle: 20, hole_r: 1.7, seat_r: 3.1}
  loaded: [{center: [0, -140], bolt_circle: 34, hole_r: 1.7, seat_r: 3.2}]
```

To record the walk in Isaac Lab, copy `record.py` next to your play script and add three lines:

```python
from record import Recorder     # after AppLauncher

rec = Recorder(env)             # after gym.make
...                             # your play loop
rec.save('gait_log.npz')
```

It records the first env. Turn off domain randomization so the masses match your URDF.

<details>
<summary><code>gait_log.npz</code> format</summary>

Rocky's log comes from Isaac Lab, but any simulator that reports joint wrenches will do. T frames, B bodies.

| Key | Shape | |
|---|---|---|
| `time` | T | s |
| `dt` | scalar | s between frames |
| `body_names` | B | same names as the URDF links |
| `body_pos_w` | T, B, 3 | link origin in world, m |
| `body_quat_w` | T, B, 4 | link rotation in world, wxyz |
| `joint_wrench_link` | T, B, 6 | force then torque from the parent on this link, about the link origin, in the link frame. N, N·m |

</details>

## How it works

`solve.py` runs a linear FEA on each part for 1 N and 1 N·m along every axis, at every joint the part carries. During
playback those solutions are scaled by the logged joint loads and added up, so there is no FEA at runtime.

Parts are meshed with quadratic tets and solved with MKL Pardiso. The outer wall is solid and everything deeper is
softened by infill², the usual scaling for open-cell foam. `pytest` checks solid and infilled beams against beam theory.

## Limitations

- One walk is one load case. Rocky's log has no falls, turns or stairs, so low stress here doesn't make a part useless.
- Rocky's 30 MPa strength is a guess. Layer direction is ignored, and prints are weaker between layers.
- The highest values sit in sharp inner corners and keep growing with a finer mesh. Look at the pattern, not the maximum.
- Loads are spread evenly over the bolt holes. A real actuator body stiffens the part, so stress around it reads high.
- Simulators average contact over a step, so real landing peaks can be higher.
- Ground load is spread over the whole sole, which smooths out heel and toe strikes. The base is held at its payload
  holes, and link inertia is lumped at the child joint.

After you change a part, update its mass in the URDF and record the walk again. A lighter leg moves differently.

## License

The code is [MIT](LICENSE). Rocky's CAD, meshes and gait log in `examples/rocky` are there to run the example and are
not covered by it.

`solve.py` uses [Gmsh](https://gmsh.info), which is GPL v2 or later (its pip package is labeled AGPL v3 or later).
Anything you ship with Gmsh bundled in has to follow its terms. The viewer doesn't use it.
