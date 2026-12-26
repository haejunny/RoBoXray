# python view.py examples/rocky
import sys, time
from pathlib import Path
import moderngl, numpy as np, yaml
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QShortcut, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                               QVBoxLayout, QWidget)
from roboxray.mesh import clean, crease, outline, read_stl
from roboxray.stress import Robot, Stress, loads, quat

ZOOM = 3  # camera distance, in robot sizes
REDS = ['#d6d6d6', '#e6c3c0', '#eda39d', '#ec7f77', '#e65a51', '#d9342d', '#b91c18', '#930f0f', '#6b0808', '#430404']
SAFE = [('#7fa8d1', 1, 'over 12'), ('#b4cbe2', 1, '6 to 12, lighten'), ('#d6d6d6', 2, '3 to 6, keep'),
        ('#ec7f77', 2, '2 to 3, reinforce'), ('#d9342d', 6, '1 to 2, reinforce'), ('#6b0808', 1, 'under 1, breaks')]
QSS = '''
* { font: 13px "Segoe UI", "Inter", "Noto Sans"; color: #000; background: #fff }
QPushButton { border: 0; padding: 0; color: #6b6b6b }
QPushButton:hover, QPushButton:checked { color: #000 }
#play { color: #000 }
#tab { padding: 15px 0 13px; border-bottom: 2px solid #fff }
#tab:checked { border-color: #000 }
#step { border: 1px solid #000; color: #000; min-width: 22px; min-height: 20px }
#dim { color: #6b6b6b }
#line { background: #d9d9d9; max-height: 1px; min-height: 1px }
QCheckBox { spacing: 7px }
QCheckBox::indicator { width: 9px; height: 9px; border: 1px solid #000 }
QCheckBox::indicator:checked { background: #000 }
'''
SOLID = '''#version 330
uniform mat4 view, proj, model;
in vec3 pos, nrm;
in float val;
out float vm;
out vec3 n;
void main() {
    vm = val;
    n = mat3(view) * mat3(model) * nrm;
    gl_Position = proj * view * model * vec4(pos, 1);
}''', '''#version 330
uniform float step;
uniform int bands;
uniform vec3 col[16];
in float vm;
in vec3 n;
out vec4 c;
void main() {
    float b = vm / step, w = fwidth(b) * .6 + 1e-6;
    int i = int(clamp(floor(b + .5), 1, bands - 1));
    c.rgb = mix(col[i - 1], col[i], smoothstep(i - w, i + w, b));
    c = vec4(c.rgb * (.84 + .16 * dot(normalize(n), vec3(.36, .48, .8))), 1);
}'''
LINE = '''#version 330
uniform mat4 view, proj, model;
in vec3 pos;
out vec3 p;
void main() { p = pos; gl_Position = proj * view * model * vec4(pos, 1); }''', '''#version 330
uniform vec4 ink;
uniform float fade;
in vec3 p;
out vec4 c;
void main() { c = ink; if (fade > 0) c.a *= clamp(1.25 - length(p) / fade, 0, 1); }'''
rgb = lambda c: [int(c[i:i + 2], 16) for i in (1, 3, 5)]


class Data:
    def __init__(self, root):
        cfg = yaml.safe_load(open(root / 'config.yaml'))
        log = np.load(root / 'gait_log.npz')
        bot = Robot(root / 'robot.urdf')
        k = int(np.searchsorted(log['time'], cfg['start']))
        self.name, self.strength = root.resolve().name, cfg['material']['strength']
        self.t, self.dt = log['time'][k:], float(log['dt'])
        self.pos, self.rot = log['body_pos_w'][k:].astype(float), quat(log['body_quat_w'][k:].astype(float))
        w = int(0.5 / self.dt)  # camera path, averaged over a stride
        pad = np.pad(self.pos[:, 0, :2], ((w, w), (0, 0)), 'edge')
        self.path = np.array([np.convolve(p, np.ones(w) / w, 'same')[w:-w] for p in pad.T]).T

        body = [str(n) for n in log['body_names']]
        res = {f.stem: np.load(f) for f in (root / 'results').glob('*.npz')}
        geo, stress = {}, {n: Stress(r['basis']) for n, r in res.items()}
        self.hot, self.rest = [], []
        for link, meshes in bot.vis.items():
            for name, R, t in meshes:
                if name not in geo:
                    v, f = clean(res[name]['verts'] / 1000, res[name]['tris'].astype(int)) if name in res else read_stl(root / 'meshes' / f'{name}.stl')
                    geo[name] = v, *crease(v, f), outline(v, f)
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R, t
                p = dict(link=link, body=body.index(link), T=T, geo=geo[name], act=name in cfg['actuators'])
                if name in res:
                    p.update(W=loads(log, bot, link, name, cfg['parts'][name]['loaded'])[k:], vm=stress[name])
                    p['hist'], p['worst'] = p['vm'].history(p['W'])
                    self.hot.append(p)
                else:
                    self.rest.append(p)
        self.hot.sort(key=lambda h: ('LR'.find(h['link'][0]), h['link']))

        box = []  # robot bounds at the first frame, the camera is framed from these
        for p in self.hot + self.rest:
            v = p['geo'][0] @ p['T'][:3, :3].T + p['T'][:3, 3]
            v = v @ self.rot[0, p['body']].T + self.pos[0, p['body']]
            box += [v.min(0), v.max(0)]
        lo, hi = np.min(box, 0), np.max(box, 0)
        self.size, self.mid = float(np.linalg.norm(hi - lo)), float(lo[2] + hi[2]) / 2


class Scene(QOpenGLWidget):
    def __init__(self, d):
        super().__init__()
        self.d, self.k, self.live, self.follow, self.actuators = d, 0, True, True, True
        self.look = np.r_[d.path[0], d.mid]
        self.az, self.el, self.dist = -0.87, 0.24, ZOOM * d.size
        e = 10 ** np.floor(np.log10(d.size / 4))
        self.cell = e * max(m for m in (1, 2, 5) if m * e <= d.size / 4)  # floor grid, 1-2-5 steps

    def set_bands(self, cols, step):
        self.cols, self.step = np.array([rgb(c) for c in cols], 'f4') / 255, step
        self.stale = True
        self.update()

    def initializeGL(self):
        self.gl = gl = moderngl.create_context(require=330)
        self.solid, self.line = gl.program(*SOLID), gl.program(*LINE)
        buf = lambda a: gl.buffer(np.ascontiguousarray(a, 'f4').tobytes())
        for p in self.d.hot + self.d.rest:
            v, src, n, idx, edge = p['geo']
            p['val'] = gl.buffer(reserve=4 * len(src))
            p['val'].clear()
            p['fill'] = gl.vertex_array(self.solid, [(buf(np.c_[v[src], n]), '3f 3f', 'pos', 'nrm'), (p['val'], 'f', 'val')],
                                        gl.buffer(idx.astype('u4').tobytes()))
            p['edge'] = gl.vertex_array(self.line, [(buf(edge), '3f', 'pos')]) if len(edge) else None
        g, seg = np.linspace(-15, 15, 31) * self.cell, []
        for a in g:
            for b, c in zip(g[:-1], g[1:]): seg += [(a, b, 0), (a, c, 0), (b, a, 0), (c, a, 0)]
        self.floor = gl.vertex_array(self.line, [(buf(seg), '3f', 'pos')])

    def paintGL(self):
        d, gl, i = self.d, self.gl, int(self.k)
        a, j = self.k - i, min(i + 1, len(d.t) - 1)
        mix = lambda x: x[i] * (1 - a) + x[j] * a
        M = np.tile(np.eye(4), (d.pos.shape[1], 1, 1))
        M[:, :3, :3], M[:, :3, 3] = mix(d.rot), mix(d.pos)
        if self.follow: self.look[:2] = mix(d.path)

        z = np.array([np.cos(self.el) * np.cos(self.az), np.cos(self.el) * np.sin(self.az), np.sin(self.el)])
        x = np.array([-np.sin(self.az), np.cos(self.az), 0])
        V, P = np.eye(4), np.zeros((4, 4))
        V[:3, :3] = x, np.cross(z, x), z
        V[:3, 3] = -V[:3, :3] @ (self.look + z * self.dist)
        f, n1, f1 = 1 / np.tan(np.radians(12)), self.dist * 0.03, self.dist + 30 * self.cell
        P[0, 0], P[1, 1], P[2, 2], P[2, 3], P[3, 2] = f * self.height() / self.width(), f, (f1 + n1) / (n1 - f1), 2 * f1 * n1 / (n1 - f1), -1
        put = lambda prog, name, m: prog[name].write(m.T.astype('f4').tobytes())

        gl.detect_framebuffer(self.defaultFramebufferObject()).use()
        gl.clear(1, 1, 1, 1)
        gl.enable(gl.DEPTH_TEST | gl.BLEND)
        gl.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE  # keep the widget opaque
        for prog in (self.solid, self.line):
            put(prog, 'view', V)
            put(prog, 'proj', P)

        gl.polygon_offset = 1, 2
        self.solid['step'], self.solid['bands'] = self.step, len(self.cols)
        self.solid['col'].write(np.resize(self.cols, (16, 3)).astype('f4').tobytes())
        for h in d.hot:
            if self.live or self.stale:
                h['val'].write((h['vm'](mix(h['W'])) if self.live else h['worst'])[h['geo'][1]].astype('f4').tobytes())
            put(self.solid, 'model', M[h['body']] @ h['T'])
            h['fill'].render()
        self.stale = False
        self.solid['bands'] = 2
        self.solid['col'].write(np.full((16, 3), 0.95, 'f4').tobytes())
        rest = [p for p in d.rest if self.actuators or not p['act']]
        for p in rest:
            put(self.solid, 'model', M[p['body']] @ p['T'])
            p['fill'].render()

        gl.polygon_offset = 0, 0
        self.line['fade'] = 0
        for p in d.hot + rest:
            if not p['edge']: continue
            self.line['ink'] = (0, 0, 0, 0.4) if 'W' in p else (0.5, 0.5, 0.5, 1)
            put(self.line, 'model', M[p['body']] @ p['T'])
            p['edge'].render(gl.LINES)
        F = np.eye(4)
        F[:2, 3] = np.round(self.look[:2] / self.cell) * self.cell
        self.line['fade'], self.line['ink'] = 12 * self.cell, (0.78, 0.78, 0.78, 1)
        put(self.line, 'model', F)
        self.floor.render(gl.LINES)

    def mousePressEvent(self, e):
        self.mouse = e.position()

    def mouseMoveEvent(self, e):
        d, self.mouse = e.position() - self.mouse, e.position()
        if e.buttons() & Qt.LeftButton:
            self.az -= d.x() * 0.008
            self.el = np.clip(self.el + d.y() * 0.008, -0.2, 1.55)
        else:
            s = self.dist * 0.425 / self.height()
            self.look[2] += d.y() * s
            if not self.follow: self.look[:2] += np.array([np.sin(self.az), -np.cos(self.az)]) * d.x() * s
        self.update()

    def wheelEvent(self, e):
        self.dist = np.clip(self.dist * 0.999**e.angleDelta().y(), 0.6 * self.d.size, 12 * self.d.size)
        self.update()


class Strips(QWidget):
    X, H = 170, 17

    def __init__(self, d, seek):
        super().__init__()
        self.d, self.seek, self.k = d, seek, 0
        self.setFixedHeight(len(d.hot) * self.H + 22)
        self.setCursor(Qt.SizeHorCursor)

    def set_bands(self, cols, step):
        self.lut, self.step = np.array([rgb(c) for c in cols], 'u1'), step
        self.build()

    def build(self):
        w = max(self.width() - self.X, 1)
        cut = np.linspace(0, len(self.d.t), w + 1).astype(int)[:-1]
        h = np.array([np.maximum.reduceat(p['hist'], cut) for p in self.d.hot])
        im = self.lut[np.minimum(h / self.step, len(self.lut) - 1).astype(int)]
        self.im = QImage(im.tobytes(), w, len(h), 3 * w, QImage.Format_RGB888).copy()
        self.update()

    def resizeEvent(self, e):
        self.build()

    def paintEvent(self, e):
        p, w, n, i, t = QPainter(self), self.width() - self.X, len(self.d.hot), int(self.k), self.d.t
        for r, h in enumerate(self.d.hot):
            y = r * self.H
            p.drawText(QRect(0, y, 120, self.H), Qt.AlignVCenter, h['link'])
            p.drawText(QRect(0, y, self.X - 20, self.H), Qt.AlignVCenter | Qt.AlignRight, f"{h['hist'][i]:.1f}")
            p.drawImage(QRect(self.X, y + 1, w, self.H - 3), self.im, QRect(0, r, self.im.width(), 1))
        p.setPen(QColor('#6b6b6b'))
        p.drawText(QRect(0, n * self.H + 3, self.X - 20, 18), Qt.AlignRight, 'MPa, top 1%')
        for s in range(int(np.ceil(t[0])), int(t[-1]) + 1):
            x = self.X + w * (s - t[0]) / (t[-1] - t[0])
            if x + 24 < self.width(): p.drawText(int(x), n * self.H + 16, f'{s} s')
        p.fillRect(int(self.X + w * self.k / (len(t) - 1)), 0, 2, n * self.H, Qt.black)

    def mousePressEvent(self, e):
        self.seek((e.position().x() - self.X) / (self.width() - self.X) * (len(self.d.t) - 1))

    mouseMoveEvent = mousePressEvent


class Window(QWidget):
    def __init__(self, d):
        super().__init__()
        self.d, self.k, self.speed, self.top = d, 0, 1, d.strength / 3
        self.setWindowTitle(f'RoBoXray - {d.name}')
        self.setStyleSheet(QSS)
        self.scene, self.strips = Scene(d), Strips(d, self.seek)
        self.build_ui()
        self.set_mode('live')
        self.last = time.perf_counter()
        self.scene.frameSwapped.connect(self.tick)

    def build_ui(self):
        def button(text, f, name='', on=None):
            b = QPushButton(text, objectName=name, checkable=on is not None, checked=bool(on))
            b.clicked.connect(f)
            b.setCursor(Qt.PointingHandCursor)
            b.setFocusPolicy(Qt.NoFocus)
            return b

        def group(items, f, now, name=''):
            box, g = QHBoxLayout(spacing=22), QButtonGroup(self)
            for text, val in items:
                b = button(text, lambda _, val=val: f(val), name, val == now)
                g.addButton(b)
                box.addWidget(b)
            return box

        def check(text, attr):
            c = QCheckBox(text, checked=True)
            c.toggled.connect(lambda on: (setattr(self.scene, attr, on), self.scene.update()))
            c.setFocusPolicy(Qt.NoFocus)
            return c

        head = QHBoxLayout(spacing=8)
        head.setContentsMargins(24, 0, 24, 0)
        head.addWidget(QLabel('<b style="font-size:15px">RoBoXray</b>'))
        head.addWidget(QLabel(self.d.name, objectName='dim'))
        head.addStretch()
        head.addLayout(group([('Live stress', 'live'), ('Worst of walk', 'worst'), ('Safety factor', 'safety')], self.set_mode, 'live', 'tab'))

        self.legend, self.unit = QGridLayout(horizontalSpacing=10, verticalSpacing=0), QLabel()
        self.less, self.more = button('−', lambda: self.set_top(-2), 'step'), button('+', lambda: self.set_top(2), 'step')
        steps = QHBoxLayout(spacing=6)
        steps.addWidget(self.less)
        steps.addWidget(self.more)
        steps.addStretch()
        panel = QWidget()
        panel.setFixedWidth(164)
        side = QVBoxLayout(panel, spacing=8)
        side.setContentsMargins(0, 0, 24, 18)
        side.addStretch()
        side.addWidget(self.unit)
        side.addLayout(self.legend)
        side.addLayout(steps)
        mid = QHBoxLayout(spacing=0)
        mid.addWidget(self.scene, 1)
        mid.addWidget(panel)

        self.play = button('Pause', self.toggle, 'play', on=True)
        self.play.setFixedWidth(44)
        self.play.setStyleSheet('text-align: left')
        self.now = QLabel()
        self.now.setFixedWidth(50)
        ctl = QHBoxLayout(spacing=24)
        ctl.addWidget(self.play)
        ctl.addWidget(self.now)
        ctl.addLayout(group([('Real time', 1), ('1/2', 0.5), ('1/4', 0.25), ('1/10', 0.1)], lambda s: setattr(self, 'speed', s), 1))
        ctl.addWidget(check('Actuators', 'actuators'))
        ctl.addWidget(check('Follow', 'follow'))
        ctl.addStretch()
        ctl.addWidget(button('Go to highest stress', self.goto_worst))
        foot = QVBoxLayout(spacing=12)
        foot.setContentsMargins(24, 12, 24, 10)
        foot.addLayout(ctl)
        foot.addWidget(self.strips)

        box = QVBoxLayout(self, spacing=0)
        box.setContentsMargins(0, 0, 0, 0)
        box.addLayout(head)
        box.addWidget(QLabel(objectName='line'))
        box.addLayout(mid, 1)
        box.addWidget(QLabel(objectName='line'))
        box.addLayout(foot)
        for key, f in {'Space': self.play.click, 'Right': lambda: self.seek(self.k + 1), 'Left': lambda: self.seek(self.k - 1)}.items():
            QShortcut(key, self, f)

    def set_mode(self, mode):
        self.mode = mode
        self.recolor()

    def set_top(self, d):
        self.top = np.clip(self.top + d, 2, 60)
        self.recolor()

    def recolor(self):
        sf = self.mode == 'safety'
        if sf:
            cols, step = [c for c, n, _ in SAFE for _ in range(n)], self.d.strength / 12
            rows = [(c, s) for c, _, s in SAFE]
        else:
            cols, step = REDS, self.top / 9
            rows = [(c, '' if i % 3 else f'{i * step:.3g}') for i, c in enumerate(REDS)]
            rows[-1] = REDS[-1], f'over {self.top:.3g}'
        while self.legend.count(): self.legend.takeAt(0).widget().setParent(None)
        for i, (c, s) in enumerate(reversed(rows)):
            box = QLabel(styleSheet=f'background: {c}')
            box.setFixedSize(16, 16)
            self.legend.addWidget(box, i, 0)
            self.legend.addWidget(QLabel(s, styleSheet='font-size: 12px'), i, 1)
        self.legend.setColumnStretch(1, 1)
        self.unit.setText(f'Strength {self.d.strength} MPa' if sf else 'von Mises, MPa')
        self.less.setVisible(not sf)
        self.more.setVisible(not sf)
        self.scene.live = self.mode == 'live'
        self.scene.set_bands(cols, step)
        self.strips.set_bands(cols, step)
        self.show_frame()

    def show_frame(self):
        self.now.setText(f'{self.d.t[0] + self.k * self.d.dt:.2f} s')
        self.scene.k = self.strips.k = self.k
        self.scene.update()
        self.strips.update()

    def tick(self):
        now = time.perf_counter()
        if self.play.isChecked():
            self.k += (now - self.last) / self.d.dt * self.speed
            if self.k > len(self.d.t) - 1: self.k = 0
            self.show_frame()
        self.last = now

    def toggle(self):
        self.play.setText('Pause' if self.play.isChecked() else 'Play')
        self.last = time.perf_counter()
        self.show_frame()

    def seek(self, k):
        self.play.setChecked(False)
        self.play.setText('Play')
        self.k = float(np.clip(k, 0, len(self.d.t) - 1))
        self.show_frame()

    def goto_worst(self):
        h = max(self.d.hot, key=lambda h: h['hist'].max())
        self.seek(int(h['hist'].argmax()))


if __name__ == '__main__':
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QApplication(sys.argv)
    win = Window(Data(Path(sys.argv[1])))
    win.resize(1280, 860)
    win.show()
    app.exec()
