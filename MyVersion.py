# swarm_hand_interactive.py
import sys
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QWidget, QPushButton,
    QComboBox, QLabel, QSlider, QHBoxLayout, QProgressBar, QGridLayout
)
from PyQt6.QtCore import QTimer, Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d


class SwarmHandInteractive(QMainWindow):
    """
    Interactive 3D swarm-hand that uses 4 arms to grip a box.
    User can click & drag the box on the 3D canvas. Arms target side faces
    (left/right/front/back). Once all 4 arms contact the box faces, the box
    is 'captured' and will move with the user's dragging.
    """
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Interactive Swarm Hand — 4-Arm Grasp")
        self.resize(1200, 800)

        # Simulation params: 4 arms, each arm has segments
        self.arms = 4
        self.seg_per_arm = 4
        self.N = self.arms * self.seg_per_arm
        self.dt = 0.06
        self.speedFactor = 1.0
        self.energy = np.full(self.N, 100.0)

        # positions
        self.X = np.zeros(self.N)
        self.Y = np.zeros(self.N)
        self.Z = np.zeros(self.N)
        self.init_neutral_pose()

        # trails
        self.trailLength = 30
        self.trailX = np.full((self.trailLength, self.N), np.nan)
        self.trailY = np.full((self.trailLength, self.N), np.nan)
        self.trailZ = np.full((self.trailLength, self.N), np.nan)

        # box (user-movable)
        self.box_center = np.array([0.0, 1.1, 0.0])  # (x, y, z)
        self.box_size = np.array([0.8, 0.6, 0.6])    # full extents (x, y, z)
        self.captured = False

        # mouse drag state
        self.dragging = False
        self.drag_start_mouse = None
        self.drag_start_box = None
        self.capture_offset = np.zeros(3)  # offset between box center and when captured

        # UI
        main = QWidget()
        self.setCentralWidget(main)
        layout = QHBoxLayout(main)

        self.fig = Figure(figsize=(7, 7))
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas)
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_box_aspect([1, 1, 1])

        # controls
        controls = QVBoxLayout()
        layout.addLayout(controls)

        self.sldSpeed = QSlider(Qt.Orientation.Horizontal)
        self.sldSpeed.setRange(1, 50)
        self.sldSpeed.setValue(15)
        self.sldSpeed.valueChanged.connect(self.update_speed)
        controls.addWidget(QLabel("Hand Speed"))
        controls.addWidget(self.sldSpeed)

        self.sldBox = QSlider(Qt.Orientation.Horizontal)
        self.sldBox.setRange(5, 30)
        self.sldBox.setValue(12)
        self.sldBox.valueChanged.connect(self.update_box_size)
        controls.addWidget(QLabel("Box Scale"))
        controls.addWidget(self.sldBox)

        self.btnReset = QPushButton("Reset")
        self.btnReset.clicked.connect(self.reset_all)
        controls.addWidget(self.btnReset)

        self.lblStatus = QLabel("Status: Ready — click near the box to drag it")
        controls.addWidget(self.lblStatus)

        controls.addWidget(QLabel("Formation Accuracy:"))
        self.formationBar = QProgressBar()
        self.formationBar.setValue(0)
        controls.addWidget(self.formationBar)

        # per-robot energy bars (compact)
        controls.addWidget(QLabel("Robot Energy"))
        energy_grid = QGridLayout()
        controls.addLayout(energy_grid)
        self.energyBars = []
        for i in range(self.N):
            bar = QProgressBar()
            bar.setMaximum(100)
            bar.setValue(100)
            bar.setFixedHeight(12)
            self.energyBars.append(bar)
            r, c = divmod(i, 4)
            energy_grid.addWidget(QLabel(f"{i+1}"), r*2, c)
            energy_grid.addWidget(bar, r*2 + 1, c)

        controls.addStretch()

        # timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_simulation)
        self.timer.start(int(self.dt * 1000))

        # ensure canvas can map clicks — connect events
        self.canvas.mpl_connect('button_press_event', self.on_mouse_press)
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.mpl_connect('button_release_event', self.on_mouse_release)

        # initial draw
        self.draw_scene()

    def init_neutral_pose(self):
        """Place arms around a neutral position (spread around the box area)."""
        idx = 0
        arm_spacing = 0.45
        base_y = 1.0
        # arms positioned at ±X (left/right) and front/back in Y direction relative to palm
        # We'll index arms: 0=left,1=right,2=front,3=back (front is +Y)
        arm_offsets = [
            np.array([-arm_spacing, base_y, 0.0]),  # left
            np.array([ arm_spacing, base_y, 0.0]),  # right
            np.array([0.0, base_y,  arm_spacing]),  # front (+Z)
            np.array([0.0, base_y, -arm_spacing]),  # back (-Z)
        ]
        for a in range(self.arms):
            base = arm_offsets[a]
            for s in range(self.seg_per_arm):
                self.X[idx] = base[0] + 0.02*s
                self.Y[idx] = base[1] + 0.10*s
                self.Z[idx] = base[2] + 0.02*s
                idx += 1

    def update_speed(self, v):
        self.speedFactor = v / 10.0

    def update_box_size(self, v):
        scale = v / 12.0
        self.box_size = np.array([0.8, 0.6, 0.6]) * scale

    def reset_all(self):
        self.init_neutral_pose()
        self.trailX.fill(np.nan)
        self.trailY.fill(np.nan)
        self.trailZ.fill(np.nan)
        self.energy[:] = 100.0
        for b in self.energyBars:
            b.setValue(100)
        self.box_center = np.array([0.0, 1.1, 0.0])
        self.captured = False
        self.lblStatus.setText("Status: Reset")

    # ---------------- Mouse interaction ----------------
    def on_mouse_press(self, event):
        # only left click
        if event.button != 1:
            return
        # compute screen projection of box center
        try:
            x2, y2, _ = proj3d.proj_transform(self.box_center[0], self.box_center[1], self.box_center[2], self.ax.get_proj())
            xpix, ypix = self.ax.transData.transform((x2, y2))
        except Exception:
            # fallback: accept click anywhere
            xpix, ypix = event.x, event.y

        dist = np.hypot(event.x - xpix, event.y - ypix)
        # start dragging only if close to projected box center (within ~80 pixels)
        if dist < 80:
            self.dragging = True
            self.drag_start_mouse = (event.x, event.y)
            self.drag_start_box = self.box_center.copy()
            self.lblStatus.setText("Dragging box...")
            # if captured, record the relative offset between box and arms so arms follow
            if self.captured:
                self.capture_offset = self.box_center.copy()
        else:
            self.dragging = False

    def on_mouse_move(self, event):
        if not self.dragging or event.x is None or event.y is None:
            return
        # Map pixel delta to data-space delta (for X and Z). We'll move X horizontally,
        # and Z vertically (screen Y -> world Z) for intuitive dragging on the 3D view.
        dx_pixels = event.x - self.drag_start_mouse[0]
        dy_pixels = event.y - self.drag_start_mouse[1]

        # canvas pixel dims
        W, H = self.canvas.get_width_height()

        # axis ranges
        xlim = self.ax.get_xlim3d()
        zlim = self.ax.get_zlim3d()
        xrange = xlim[1] - xlim[0]
        zrange = zlim[1] - zlim[0]

        # convert pixel delta to world delta (simple linear mapping)
        world_dx = dx_pixels / W * xrange * 1.2
        world_dz = -dy_pixels / H * zrange * 1.2

        new_center = self.drag_start_box.copy()
        new_center[0] += world_dx   # change X
        new_center[2] += world_dz   # change Z

        # Optionally allow vertical move (Y) with Shift pressed
        modifiers = QApplication.keyboardModifiers()
        if modifiers == Qt.KeyboardModifier.ShiftModifier:
            # use vertical mouse movement to modify Y
            ylim = self.ax.get_ylim3d()
            yrange = ylim[1] - ylim[0]
            world_dy = -dy_pixels / H * yrange * 1.0
            new_center[1] = max(0.3, self.drag_start_box[1] + world_dy)

        # update box center
        if self.captured:
            # If captured, move both box and arms by delta from previous capture offset
            delta = new_center - self.box_center
            self.box_center = new_center
            # arms should follow — we'll let update_simulation move them toward their new targets
        else:
            self.box_center = new_center

        # redraw quickly
        self.draw_scene()

    def on_mouse_release(self, event):
        if event.button != 1:
            return
        if self.dragging:
            self.dragging = False
            if self.captured:
                self.lblStatus.setText("Captured — box locked to arms")
            else:
                self.lblStatus.setText("Released — arms will try to grasp")
        self.draw_scene()

    # ---------------- Formation targets (4 arms) ----------------
    def formation_targets(self):
        """
        For each arm segment produce a target that lies outside the corresponding box face.
        Arms: 0=left(-X face),1=right(+X face),2=front(+Y face),3=back(-Y face)
        Each arm moves toward its face center but stops at a small cushion distance from the real face so no penetration.
        """
        targets = np.zeros((self.N, 3))
        bx, by, bz = self.box_center
        sx, sy, sz = self.box_size / 2.0

        # face centers (world coords)
        face_centers = [
            np.array([bx - sx, by, bz]),  # left (-X)
            np.array([bx + sx, by, bz]),  # right (+X)
            np.array([bx, by + sy, bz]),  # top/front in Y (+Y)
            np.array([bx, by - sy, bz]),  # bottom/back in Y (-Y)
        ]
        # outward normals for each face (pointing away from box center)
        normals = [
            np.array([-1.0, 0.0, 0.0]),
            np.array([ 1.0, 0.0, 0.0]),
            np.array([ 0.0, 1.0, 0.0]),
            np.array([ 0.0,-1.0, 0.0]),
        ]

        idx = 0
        for a in range(self.arms):
            face = face_centers[a]
            normal = normals[a]
            # cushion distance to remain outside box surface
            base_cushion = 0.06
            for s in range(self.seg_per_arm):
                frac = (s + 1) / self.seg_per_arm
                cushion = base_cushion + 0.03 * (self.seg_per_arm - s)
                # move a bit offset along normal and slightly stagger along the face
                lateral = np.array([
                    0.03 * (a - 1.5),              # small x stagger by arm index
                    -0.02 * s,                     # downwards for earlier segments
                    0.02 * (s - self.seg_per_arm/2)  # small z stagger
                ])
                # target = face + normal*(cushion) + lateral projected appropriately
                target = face + normal * (cushion + 0.02 * s) + lateral
                targets[idx] = target
                idx += 1
        return targets

    # ---------------- Simulation update ----------------
    def update_simulation(self):
        # move robots toward targets each frame
        targets = self.formation_targets()

        Kp = 1.6  # control gain
        for j in range(self.N):
            # PD-like proportional movement
            pos = np.array([self.X[j], self.Y[j], self.Z[j]])
            err = targets[j] - pos
            vel = Kp * err
            maxv = 1.5
            spd = np.linalg.norm(vel)
            if spd > maxv:
                vel = vel / spd * maxv
                spd = maxv
            self.X[j] += vel[0] * self.dt * self.speedFactor
            self.Y[j] += vel[1] * self.dt * self.speedFactor
            self.Z[j] += vel[2] * self.dt * self.speedFactor

            # energy drain
            self.energy[j] -= 0.04 * min(1.0, spd) * self.speedFactor
            self.energy[j] = max(0.0, self.energy[j])
            self.energyBars[j].setValue(int(self.energy[j]))

            # trails
            self.trailX[:, j] = np.roll(self.trailX[:, j], 1)
            self.trailY[:, j] = np.roll(self.trailY[:, j], 1)
            self.trailZ[:, j] = np.roll(self.trailZ[:, j], 1)
            self.trailX[0, j] = self.X[j]
            self.trailY[0, j] = self.Y[j]
            self.trailZ[0, j] = self.Z[j]

        # formation accuracy
        dists = np.linalg.norm(np.column_stack((self.X, self.Y, self.Z)) - targets, axis=1)
        formation_err = np.mean(dists)
        formation_accuracy = max(0, 100 - formation_err * 60)
        self.formationBar.setValue(int(formation_accuracy))

        # capture logic: require at least one segment of each arm to be close enough to its face
        targets_by_arm = targets.reshape((self.arms, self.seg_per_arm, 3))
        captured_arms = 0
        arm_threshold = 0.12  # distance threshold to consider arm contacting face
        for a in range(self.arms):
            seg_pos = np.column_stack((self.X[a*self.seg_per_arm:(a+1)*self.seg_per_arm],
                                       self.Y[a*self.seg_per_arm:(a+1)*self.seg_per_arm],
                                       self.Z[a*self.seg_per_arm:(a+1)*self.seg_per_arm]))
            seg_targets = targets_by_arm[a]
            d = np.linalg.norm(seg_pos - seg_targets, axis=1)
            if np.any(d < arm_threshold):
                captured_arms += 1

        if (not self.captured) and (captured_arms == self.arms):
            self.captured = True
            self.lblStatus.setText("Box captured by 4 arms — drag anywhere to move it")
        elif self.captured and captured_arms < self.arms:
            # if some arms lost contact, release
            self.captured = False
            self.lblStatus.setText("Box released — arms trying to re-grasp")
        elif not self.captured:
            self.lblStatus.setText(f"Approaching — {captured_arms}/4 arms contacting")

        # if captured, arms should stay relative to the box: we'll set robot positions relative to target to follow box movement smoothly
        if self.captured:
            # simply nudge robot positions toward the target positions (they already follow targets each frame)
            pass

        # draw scene
        self.draw_scene()

    # ---------------- Drawing ----------------
    def draw_scene(self):
        self.ax.clear()
        self.ax.set_xlim3d(-1.2, 1.2)
        self.ax.set_ylim3d(0.2, 2.4)
        self.ax.set_zlim3d(-1.0, 1.0)
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.set_zlabel("Z")
        self.ax.set_title("Interactive 3D — Drag the box (or Shift+drag for Y)")

        # trails
        for j in range(self.N):
            tx, ty, tz = self.trailX[:, j], self.trailY[:, j], self.trailZ[:, j]
            mask = ~np.isnan(tx)
            if np.any(mask):
                self.ax.plot(tx[mask], ty[mask], tz[mask], alpha=0.25, linewidth=1)

        # draw robots (scatter)
        self.ax.scatter(self.X, self.Y, self.Z, s=60, c='tab:blue', depthshade=True)

        # label arms (tip segment)
        for a in range(self.arms):
            tip = a*self.seg_per_arm + (self.seg_per_arm - 1)
            self.ax.text(self.X[tip], self.Y[tip], self.Z[tip] + 0.03, f"A{a+1}", color='red')

        # draw box wireframe & face centers
        bx, by, bz = self.box_center
        sx, sy, sz = self.box_size / 2.0
        corners = np.array([
            [bx - sx, by - sy, bz - sz],
            [bx + sx, by - sy, bz - sz],
            [bx + sx, by + sy, bz - sz],
            [bx - sx, by + sy, bz - sz],
            [bx - sx, by - sy, bz + sz],
            [bx + sx, by - sy, bz + sz],
            [bx + sx, by + sy, bz + sz],
            [bx - sx, by + sy, bz + sz],
        ])
        edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
        for e in edges:
            p1, p2 = corners[e[0]], corners[e[1]]
            self.ax.plot([p1[0], p2[0]],[p1[1], p2[1]],[p1[2], p2[2]], color='gray', linewidth=1.2)

        # mark face centers (visual aid)
        face_centers = [
            np.array([bx - sx, by, bz]),
            np.array([bx + sx, by, bz]),
            np.array([bx, by + sy, bz]),
            np.array([bx, by - sy, bz]),
        ]
        for fc in face_centers:
            self.ax.scatter([fc[0]], [fc[1]], [fc[2]], s=50, c='orange')

        # info
        state = "Captured" if self.captured else "Free"
        self.ax.text2D(0.02, 0.95, f"State: {state}   Box center: ({bx:.2f}, {by:.2f}, {bz:.2f})", transform=self.ax.transAxes)

        self.canvas.draw_idle()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = SwarmHandInteractive()
    win.show()
    sys.exit(app.exec())
