# Revisions

## First update

### v0.1.2

- `record.py` records `gait_log.npz` from any Isaac Lab env.

### v0.1.1

- Parts are solved as a solid wall over softer infill instead of solid plastic.
- The viewer draws with plain OpenGL. Installing it no longer pulls in VTK and Matplotlib.
- Actuators in the Rocky example are plain cylinders.

### v0.1.0

- Plays back a recorded walk with live stress on every link, plus worst-of-walk and safety factor views.
- Solves your own parts from STEP files with `solve.py`. Rocky is included as the example.
