# HALS — High-Speed Adaptive Landing System
### Complete Setup & Run Guide

---

## Project Structure

```
HALS/
├── main.py                        ← Master mission loop (run this)
├── requirements.txt
├── config/
│   ├── config.yaml                ← All tunable parameters
│   └── yolo/                      ← Place YOLO model files here
│       ├── yolo.cfg
│       ├── yolo.weights
│       └── obj.names
├── core/
│   ├── camera.py                  ← Stage 1: Camera input
│   ├── detector.py                ← Stage 2: YOLO + ArUco
│   ├── optical_flow.py            ← Stage 3: LK + Farneback flow
│   ├── kalman_filter.py           ← Stage 4: State estimation
│   ├── surface_validator.py       ← Stage 5: Surface check
│   ├── pid_controller.py          ← Stage 6 & 7a: PID alignment
│   ├── touchdown_detector.py      ← Stage 7b & 9: Wind + touchdown
│   ├── fault_detector.py          ← Stage 8: Fail-safe logic
│   └── flight_controller.py       ← MAVLink / DroneKit interface
├── utils/
│   ├── config_loader.py
│   ├── logger.py
│   └── hud.py
├── scripts/
│   ├── setup_pi.sh                ← Run once to configure Pi
│   ├── calibrate_camera.py        ← Camera intrinsics calibration
│   ├── generate_aruco_marker.py   ← Print the landing marker
│   ├── tune_pid.py                ← Live PID tuner
│   └── hals.service               ← Systemd auto-start
├── tests/
│   ├── test_vision_only.py        ← Test vision stack (no drone)
│   ├── test_mavlink.py            ← Test FC connection
│   └── test_gpio.py               ← Test contact sensor wiring
└── logs/                          ← Auto-created, stores flight logs
```

---

## Hardware You Need

| Component | Recommended |
|---|---|
| Companion computer | Raspberry Pi 4B (4GB RAM) |
| Camera | Raspberry Pi Camera Module v2 (or USB webcam) |
| Flight controller | Pixhawk 4 / Cube Orange / Pixhawk 2.4.8 |
| Landing marker | Printed ArUco ID 42, 20×20 cm, laminated |
| Contact sensor | Normally-open limit switch (spring-loaded) |
| Connection | USB-to-TTL UART cable OR direct UART pins |

---

## PART 1 — Wiring

### A. Raspberry Pi ↔ Pixhawk (UART)

```
Raspberry Pi 4         Pixhawk TELEM2 Port
─────────────          ──────────────────
Pin 6  (GND)    ────── GND
Pin 8  (TX / GPIO14) ── RX
Pin 10 (RX / GPIO15) ── TX
```

> IMPORTANT: Pixhawk TELEM2 is 3.3V logic. Raspberry Pi GPIO is also 3.3V.
> Do NOT use the USB connection for both power and MAVLink at the same time.
> Config: 57600 baud, 8N1 (already set in config.yaml)

### B. Contact Sensor (Limit Switch) ↔ Raspberry Pi

```
Raspberry Pi 4         Limit Switch
─────────────          ────────────
Pin 9  (GND)    ────── Terminal A
Pin 11 (GPIO17) ────── Terminal B
```

The code uses an internal pull-up resistor.
Switch OPEN = GPIO reads HIGH (no contact).
Switch CLOSED = GPIO reads LOW (touchdown detected).

### C. Camera ↔ Raspberry Pi

For PiCamera v2: Plug ribbon cable into CSI port (silver contacts face USB ports).
For USB webcam: Plug into any USB 3.0 port and change `index: 0` in config.yaml.

### D. Full Wiring Diagram (ASCII)

```
                    ┌────────────────────┐
                    │   Raspberry Pi 4   │
                    │                    │
  PiCamera ─[CSI]──┤                    │
                    │  GPIO17 ──────────┬┤── Limit Switch ── GND
                    │  TX(GPIO14) ──────┤│
                    │  RX(GPIO15) ──────┤│──── TELEM2 (Pixhawk)
                    │  GND ─────────────┘│
                    │                    │
                    │  [USB-C Power 5V]  │
                    └────────────────────┘
                              │
                         [USB Cable]
                              │
                    ┌─────────────────┐
                    │    Laptop/PC    │ ← for setup, monitoring
                    │   (SSH into Pi) │
                    └─────────────────┘
```

---

## PART 2 — Software Setup (Run on Raspberry Pi)

### Step 1: Flash and boot Raspberry Pi OS
Use Raspberry Pi Imager → Raspberry Pi OS Lite (64-bit).
Enable SSH and set hostname/WiFi in Imager settings.

### Step 2: SSH into the Pi
```bash
ssh pi@raspberrypi.local
```

### Step 3: Clone the project
```bash
cd /home/pi
git clone <your-repo-url> HALS
# OR copy the HALS folder via scp:
# scp -r ./HALS pi@raspberrypi.local:/home/pi/
```

### Step 4: Run the setup script
```bash
cd /home/pi/HALS
chmod +x scripts/setup_pi.sh
./scripts/setup_pi.sh
```

This installs all dependencies, enables UART, sets GPIO permissions,
and installs the systemd service.

### Step 5: Reboot
```bash
sudo reboot
```

---

## PART 3 — Calibration (One-time, Critical)

### Step 6: Calibrate the camera
Print a 9×6 checkerboard (25mm squares).
Hold it in front of the camera at various angles.

```bash
python3 scripts/calibrate_camera.py --squares 9 6 --size 0.025
```

Press SPACE to capture 20+ frames, then Q.
Copy the printed fx, fy, cx, cy, dist_coeffs values into `config/config.yaml`.

### Step 7: Generate and print the ArUco landing marker
```bash
python3 scripts/generate_aruco_marker.py --id 42 --size 600 --out marker.png
```

Print `marker.png` at exactly **20×20 cm** on stiff card or laminate it.
Attach to the centre of the landing platform (top of vehicle roof/trunk).

---

## PART 4 — Testing (Do in This Order)

### Step 8: Test vision stack only (no drone needed)
Hold the printed ArUco marker in front of the camera.
```bash
python3 tests/test_vision_only.py
```
You should see the HUD window with the marker detected, Kalman tracking,
and PID output values. Press Q to exit.

### Step 9: Test contact sensor
With the limit switch wired to GPIO17:
```bash
python3 tests/test_gpio.py
```
Press the switch — you should see "TRIGGERED" in terminal.

### Step 10: Test MAVLink connection to Pixhawk
With Pi connected to Pixhawk via UART:
```bash
python3 tests/test_mavlink.py
```
Expected output: firmware version, GPS fix, battery voltage.

### Step 11: Tune PID (optional but recommended)
```bash
python3 scripts/tune_pid.py
```
Hold the marker and move it around. Use P/p I/i D/d keys to adjust gains
until the error bars settle quickly without oscillating.
Paste the final values into config.yaml.

---

## PART 5 — Running the Full Mission

### Step 12: First flight — vision only, no MAVLink commands
```bash
python3 main.py --no-fly --display
```
This runs everything except sending velocity commands. Verify all 9 stages
work correctly in the HUD before flying.

### Step 13: Full autonomous mission
```bash
python3 main.py --display
```

Without a screen (headless, production):
```bash
python3 main.py
```

With detailed logging to file:
```bash
python3 main.py 2>&1 | tee logs/mission.log
```

### Step 14: Auto-start on boot (production deployment)
```bash
sudo systemctl enable hals
sudo systemctl start hals
# Monitor:
journalctl -u hals -f
```

---

## PART 6 — config.yaml Quick Reference

| Parameter | What it does | Default |
|---|---|---|
| `camera.fps` | Capture framerate | 30 |
| `aruco.marker_id` | ID on your printed marker | 42 |
| `aruco.marker_size_m` | Physical marker size in metres | 0.20 |
| `touchdown.flow_threshold` | px/frame below which = co-moving | 2.0 |
| `touchdown.confirm_frames` | Consecutive frames before shutdown | 5 |
| `touchdown.contact_gpio_pin` | BCM pin for limit switch | 17 |
| `pid.lateral_kp/ki/kd` | Lateral alignment PID gains | 0.003/0.0001/0.001 |
| `pid.descent_target_area` | Marker px² area at touchdown height | 18000 |
| `fault_detection.max_lost_frames` | Frames before abort | 10 |
| `mavlink.connection_string` | Serial path to Pixhawk | /dev/ttyAMA0 |

---

## Troubleshooting

**Camera not found**
```bash
ls /dev/video*          # should show /dev/video0
vcgencmd get_camera     # for PiCamera: should say "detected=1"
```
If using PiCamera, ensure it is enabled:
```bash
sudo raspi-config → Interface Options → Camera → Enable
```

**MAVLink connection fails**
```bash
ls /dev/ttyAMA0         # must exist after UART enable + reboot
# Test raw UART:
screen /dev/ttyAMA0 57600
# Should show garbled bytes (MAVLink binary)
```
Check that `enable_uart=1` and `dtoverlay=disable-bt` are in `/boot/config.txt`.

**ArUco not detected**
- Ensure marker is printed at correct size (20×20 cm physical)
- Ensure `marker_id: 42` in config matches the printed marker
- Check lighting — avoid glare on laminated marker
- Run `tests/test_vision_only.py` and verify green bounding box appears

**GPIO switch not triggering**
```bash
python3 tests/test_gpio.py
# Manually short pin 11 to GND with a jumper wire — should show TRIGGERED
```

**High CPU on Pi**
Edit config.yaml: lower `camera.fps` to 15 or `camera.width/height` to 320×240
for initial testing.

---

## Safety Checklist Before Every Flight

- [ ] ArUco marker firmly attached to platform centre
- [ ] Camera lens clean, no smudges
- [ ] Limit switch wired and tested (`test_gpio.py`)
- [ ] MAVLink connection verified (`test_mavlink.py`)
- [ ] Battery fully charged
- [ ] config.yaml `max_abort_altitude_m` set appropriately
- [ ] A human operator with RC transmitter ready to override at any time
- [ ] First run always with `--no-fly` to verify vision
