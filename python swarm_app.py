import sys
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QWidget, QPushButton,
    QComboBox, QLabel, QSlider, QHBoxLayout, QProgressBar
)
from PyQt6.QtCore import QTimer, Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# ---------------- Swarm Simulation ---------------- #
class SwarmCatchApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Swarm Catch Simulation with Radar Sweep")
        self.resize(1000, 750)

        # --- Simulation Parameters --- #
        self.N = 10
        self.R = 5
        self.dt = 0.1
        self.speedFactor = 1.0
        self.capture_radius = 0.5
        self.energy = np.full(self.N, 100.0)

        # robot states
        self.X = self.R*np.cos(np.linspace(0, 2*np.pi, self.N))
        self.Y = self.R*np.sin(np.linspace(0, 2*np.pi, self.N))
        self.VX = np.zeros(self.N)
        self.VY = np.zeros(self.N)

        # trails
        self.trailLength = 60
        self.trailX = np.full((self.trailLength, self.N), np.nan)
        self.trailY = np.full((self.trailLength, self.N), np.nan)

        # object
        self.object_pos = np.array([0.0, 0.0])
        self.obj_angle = 0
        self.object_type = "Ball"
        self.captured = False

        # radar sweep
        self.radar_angle = 0

        # --- GUI Layout --- #
        self.main_widget = QWidget()
        self.setCentralWidget(self.main_widget)
        layout = QHBoxLayout(self.main_widget)

        # Left: Matplotlib
        self.fig = Figure(figsize=(6,6))
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas)
        self.ax = self.fig.add_subplot(111)

        # Radar inset
        self.axRadar = self.ax.inset_axes([0.7, 0.7, 0.25, 0.25])

        # Right: Controls
        controls = QVBoxLayout()
        layout.addLayout(controls)

        self.ddObject = QComboBox()
        self.ddObject.addItems(["Ball", "Butterfly", "Intruder"])
        self.ddObject.currentTextChanged.connect(self.change_object)
        controls.addWidget(QLabel("Object Type:"))
        controls.addWidget(self.ddObject)

        self.ddFormation = QComboBox()
        self.ddFormation.addItems(["Circle", "Line", "Spiral", "Dynamic"])
        controls.addWidget(QLabel("Formation:"))
        controls.addWidget(self.ddFormation)

        self.sldSpeed = QSlider(Qt.Orientation.Horizontal)
        self.sldSpeed.setMinimum(1)
        self.sldSpeed.setMaximum(50)
        self.sldSpeed.setValue(10)
        self.sldSpeed.valueChanged.connect(self.update_speed)
        controls.addWidget(QLabel("Speed:"))
        controls.addWidget(self.sldSpeed)

        self.btnReset = QPushButton("🔄 Reset")
        self.btnReset.clicked.connect(self.reset_positions)
        controls.addWidget(self.btnReset)

        self.btnStartStop = QPushButton("▶ Start / ⏸ Stop")
        self.btnStartStop.clicked.connect(self.toggle_timer)
        controls.addWidget(self.btnStartStop)

        self.lblStatus = QLabel("Status: Running...")
        controls.addWidget(self.lblStatus)

        # Formation Error Progress
        controls.addWidget(QLabel("Formation Accuracy:"))
        self.formationBar = QProgressBar()
        self.formationBar.setValue(100)
        controls.addWidget(self.formationBar)

        # Energy bars
        self.energyBars = []
        for i in range(self.N):
            bar = QProgressBar()
            bar.setValue(100)
            controls.addWidget(QLabel(f"Robot {i+1} Energy:"))
            controls.addWidget(bar)
            self.energyBars.append(bar)

        controls.addStretch()

        # Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_simulation)
        self.timer.start(int(self.dt*1000))

    # ---------------- GUI Callbacks ---------------- #
    def change_object(self, text):
        self.object_type = text
        self.obj_angle = 0
        self.object_pos = np.array([0.0, 0.0])
        self.captured = False
        self.lblStatus.setText(f"Status: Object = {text}")

    def update_speed(self, value):
        self.speedFactor = value / 10.0

    def reset_positions(self):
        theta = np.linspace(0, 2*np.pi, self.N)
        self.X = self.R*np.cos(theta)
        self.Y = self.R*np.sin(theta)
        self.VX = np.zeros(self.N)
        self.VY = np.zeros(self.N)
        self.trailX.fill(np.nan)
        self.trailY.fill(np.nan)
        self.energy[:] = 100
        self.object_pos = np.array([0.0, 0.0])
        self.obj_angle = 0
        self.captured = False
        self.lblStatus.setText("Status: Reset Done")

    def toggle_timer(self):
        if self.timer.isActive():
            self.timer.stop()
            self.lblStatus.setText("Status: Paused")
        else:
            self.timer.start(int(self.dt*1000))
            self.lblStatus.setText("Status: Running...")

    # ---------------- Simulation Update ---------------- #
    def update_object(self):
        if self.captured:
            return
        self.obj_angle += 0.1
        if self.object_type == "Ball":
            self.object_pos[0] = 4*np.sin(0.5*self.obj_angle)
            self.object_pos[1] = 3*np.cos(0.3*self.obj_angle)
        elif self.object_type == "Butterfly":
            self.object_pos[0] = 4*np.sin(0.2*self.obj_angle)
            self.object_pos[1] = 2*np.sin(self.obj_angle)*np.cos(0.5*self.obj_angle)
        elif self.object_type == "Intruder":
            self.object_pos[0] = 5*np.sin(0.15*self.obj_angle) + np.sin(2*self.obj_angle)
            self.object_pos[1] = 4*np.cos(0.25*self.obj_angle) + 0.5*np.sin(3*self.obj_angle)

    def update_targets(self):
        formation = self.ddFormation.currentText()
        if formation == "Circle":
            theta = np.linspace(0, 2*np.pi, self.N)
            return (self.R*np.cos(theta), self.R*np.sin(theta))
        elif formation == "Line":
            return (np.linspace(-self.R, self.R, self.N), np.zeros(self.N))
        elif formation == "Spiral":
            theta = np.linspace(0, 4*np.pi, self.N)
            a = 0.3
            return (a*theta*np.cos(theta), a*theta*np.sin(theta))
        elif formation == "Dynamic":
            return (np.full(self.N, self.object_pos[0]),
                    np.full(self.N, self.object_pos[1]))
        return (self.X, self.Y)

    def update_simulation(self):
        self.update_object()
        X_target, Y_target = self.update_targets()

        # Robot motion
        for j in range(self.N):
            if self.energy[j] <= 0:
                continue
            X_error = X_target[j] - self.X[j]
            Y_error = Y_target[j] - self.Y[j]
            self.VX[j] = 0.5 * X_error
            self.VY[j] = 0.5 * Y_error
            self.X[j] += self.VX[j] * self.dt * self.speedFactor
            self.Y[j] += self.VY[j] * self.dt * self.speedFactor

            # energy drain
            self.energy[j] -= 0.05 * self.speedFactor
            if self.energy[j] < 0:
                self.energy[j] = 0
            self.energyBars[j].setValue(int(self.energy[j]))

            # trails
            self.trailX[:,j] = np.roll(self.trailX[:,j],1)
            self.trailY[:,j] = np.roll(self.trailY[:,j],1)
            self.trailX[0,j] = self.X[j]
            self.trailY[0,j] = self.Y[j]

        # Capture check
        if not self.captured:
            dists = np.sqrt((self.X - self.object_pos[0])**2 + (self.Y - self.object_pos[1])**2)
            if np.any(dists < self.capture_radius):
                self.captured = True
                self.lblStatus.setText("🎉 Object Captured!")

        # Formation Error
        formation_err = np.mean(np.sqrt((self.X - X_target)**2 + (self.Y - Y_target)**2))
        formation_accuracy = max(0, 100 - formation_err*20)
        self.formationBar.setValue(int(formation_accuracy))

        # Main plot
        self.ax.clear()
        for j in range(self.N):
            self.ax.plot(self.trailX[:,j], self.trailY[:,j], '-', color='blue', alpha=0.4)
            self.ax.plot(self.X[j], self.Y[j], 'bo', markersize=8)
            # Label robots
            self.ax.text(self.X[j]+0.2, self.Y[j]+0.2, str(j+1), fontsize=8, color="red")
        if self.captured:
            self.ax.plot(self.object_pos[0], self.object_pos[1], 'ro', markersize=15, alpha=0.8)
        else:
            self.ax.plot(self.object_pos[0], self.object_pos[1], 'ks', markersize=12)
        self.ax.set_xlim(-7,7)
        self.ax.set_ylim(-7,7)
        self.ax.set_title("Swarm Catch Simulation")
        self.ax.grid(True)

        # Radar plot with sweep
        self.axRadar.clear()
        self.axRadar.set_xlim(-10, 10)
        self.axRadar.set_ylim(-10, 10)
        self.axRadar.set_title("Radar", fontsize=8)
        self.axRadar.grid(True)

        # Radar sweep angle
        self.radar_angle = (self.radar_angle + 5) % 360
        theta = np.deg2rad(self.radar_angle)
        self.axRadar.plot([0, 10*np.cos(theta)], [0, 10*np.sin(theta)], color="lime", linewidth=2)

        # Blips: highlight only when sweep is close
        for j in range(self.N):
            angle_to_robot = np.degrees(np.arctan2(self.Y[j], self.X[j])) % 360
            if abs(angle_to_robot - self.radar_angle) < 10:
                self.axRadar.plot(self.X[j], self.Y[j], 'go', markersize=5)
        angle_to_obj = np.degrees(np.arctan2(self.object_pos[1], self.object_pos[0])) % 360
        if abs(angle_to_obj - self.radar_angle) < 10:
            self.axRadar.plot(self.object_pos[0], self.object_pos[1], 'ro', markersize=6)

        self.canvas.draw()

# ---------------- Run App ---------------- #
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SwarmCatchApp()
    window.show()
    sys.exit(app.exec())
