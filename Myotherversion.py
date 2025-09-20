import sys
import numpy as np
from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSlider, QLabel
from PyQt6.QtCore import Qt, QTimer
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

class RoboticArmSimulator(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Robotic Arm Swarm Grasp")
        self.resize(1200, 800)

        # --- Simulation parameters ---
        self.dt = 0.05
        self.arm_segments = 3
        self.num_arms = 4
        self.arms_base = np.array([
            [1.0, 0, 0],    # Right
            [-1.0, 0, 0],   # Left
            [0, 1.0, 0],    # Front
            [0, -1.0, 0],   # Back
        ])
        # Approach directions
        self.approach_dirs = np.array([
            [-1,0,0],  # Right arm approaches left
            [1,0,0],   # Left arm approaches right
            [0,-1,0],  # Front arm approaches back
            [0,1,0],   # Back arm approaches front
        ])
        self.box_pos = np.array([0.0, 0.0, 0.3])
        self.box_size = np.array([0.4, 0.4, 0.4])
        self.arm_targets = self.compute_arm_targets()
        self.arm_segments_pos = np.zeros((self.num_arms, self.arm_segments, 3))
        self.speed = 0.2

        # --- GUI layout ---
        main = QWidget()
        self.setCentralWidget(main)
        layout = QHBoxLayout(main)

        # Matplotlib canvas
        self.fig = Figure()
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas)

        # Controls
        control_layout = QVBoxLayout()
        layout.addLayout(control_layout)
        self.sliders = {}
        for i, axis in enumerate(['X','Y','Z']):
            lbl = QLabel(f"Box {axis}")
            control_layout.addWidget(lbl)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setMinimum(-100)
            slider.setMaximum(100)
            slider.setValue(int(self.box_pos[i]*100))
            slider.valueChanged.connect(self.reset_arm_targets)
            self.sliders[axis] = slider
            control_layout.addWidget(slider)

        # Timer for simulation
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_simulation)
        self.timer.start(int(self.dt*1000))

    def compute_arm_targets(self):
        """Compute exact targets at the box walls for each arm."""
        targets = []
        half_box = self.box_size / 2.0
        for i in range(self.num_arms):
            dir = self.approach_dirs[i]
            target = self.box_pos.copy()
            if dir[0] != 0:  # X-axis wall
                target[0] += dir[0] * half_box[0]
            elif dir[1] != 0:  # Y-axis wall
                target[1] += dir[1] * half_box[1]
            elif dir[2] != 0:  # Z-axis wall
                target[2] += dir[2] * half_box[2]
            targets.append(target)
        return np.array(targets)

    def reset_arm_targets(self):
        """Update box position and recompute targets for all arms."""
        self.box_pos[0] = self.sliders['X'].value()/100
        self.box_pos[1] = self.sliders['Y'].value()/100
        self.box_pos[2] = self.sliders['Z'].value()/100
        self.arm_targets = self.compute_arm_targets()
        # Optional: reset arm positions so they start moving fresh
        self.arm_segments_pos = np.zeros((self.num_arms, self.arm_segments, 3))

    def update_simulation(self):
        self.ax.clear()
        self.ax.set_xlim(-1.5, 1.5)
        self.ax.set_ylim(-1.5, 1.5)
        self.ax.set_zlim(0, 1.5)
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.set_zlabel("Z")

        # Draw box
        sx, sy, sz = self.box_size/2
        bx, by, bz = self.box_pos
        corners = np.array([
            [bx-sx, by-sy, bz-sz],
            [bx+sx, by-sy, bz-sz],
            [bx+sx, by+sy, bz-sz],
            [bx-sx, by+sy, bz-sz],
            [bx-sx, by-sy, bz+sz],
            [bx+sx, by-sy, bz+sz],
            [bx+sx, by+sy, bz+sz],
            [bx-sx, by+sy, bz+sz]
        ])
        edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
        for e in edges:
            p1 = corners[e[0]]
            p2 = corners[e[1]]
            self.ax.plot([p1[0],p2[0]], [p1[1],p2[1]], [p1[2],p2[2]], color='red', linewidth=2)

        # --- Update arms ---
        for i in range(self.num_arms):
            base = self.arms_base[i]
            target = self.arm_targets[i]
            prev = base
            # Divide straight line from base to target into segments
            for s in range(self.arm_segments):
                pos = base + (target - base) * (s + 1) / self.arm_segments
                self.arm_segments_pos[i, s] = pos
                self.ax.plot([prev[0], pos[0]],
                             [prev[1], pos[1]],
                             [prev[2], pos[2]],
                             color='blue', linewidth=4)
                prev = pos

        self.canvas.draw()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RoboticArmSimulator()
    window.show()
    sys.exit(app.exec())
