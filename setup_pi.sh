#!/bin/bash
# =============================================================
#  HALS — Raspberry Pi Setup Script
#  Run once after cloning the project:
#      chmod +x scripts/setup_pi.sh
#      ./scripts/setup_pi.sh
# =============================================================

set -e
HALS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "=============================================="
echo " HALS Setup — Working dir: $HALS_DIR"
echo "=============================================="

# ---- System packages ----
echo "[1/6] Installing system packages..."
sudo apt-get update -qq
sudo apt-get install -y \
    python3-pip python3-dev python3-numpy \
    libopencv-dev python3-opencv \
    libatlas-base-dev \
    python3-picamera2 \
    i2c-tools \
    git curl

# ---- Enable UART for Pixhawk (disables BT to free /dev/ttyAMA0) ----
echo "[2/6] Enabling UART on /dev/ttyAMA0..."
if ! grep -q "enable_uart=1" /boot/config.txt; then
    echo "enable_uart=1" | sudo tee -a /boot/config.txt
fi
if ! grep -q "dtoverlay=disable-bt" /boot/config.txt; then
    echo "dtoverlay=disable-bt" | sudo tee -a /boot/config.txt
fi
# Remove console on serial from cmdline.txt
sudo sed -i 's/console=serial0,115200 //' /boot/cmdline.txt || true
sudo systemctl disable hciuart 2>/dev/null || true
echo "    UART configured. Reboot required to take effect."

# ---- Python packages ----
echo "[3/6] Installing Python packages..."
pip3 install --break-system-packages -r "$HALS_DIR/requirements.txt"

# ---- YOLO placeholder directory ----
echo "[4/6] Creating YOLO model directory..."
mkdir -p "$HALS_DIR/config/yolo"
cat > "$HALS_DIR/config/yolo/README.txt" << 'EOF'
Place your YOLO model files here:
  yolo.cfg       - network architecture
  yolo.weights   - trained weights
  obj.names      - class names (one per line, "platform" on line 1)

To train your own:
  1. Collect 200+ images of your landing platform
  2. Label with LabelImg (class: "platform")
  3. Train with darknet or use a pre-trained tiny-yolo and fine-tune
  4. Copy the 3 files above into this directory

Without these files, HALS runs in ArUco-only mode (fully functional).
EOF

# ---- Logs directory ----
mkdir -p "$HALS_DIR/logs"

# ---- Install systemd service (optional) ----
echo "[5/6] Installing systemd service (optional auto-start)..."
sudo cp "$HALS_DIR/scripts/hals.service" /etc/systemd/system/
sudo sed -i "s|/home/pi/HALS|$HALS_DIR|g" /etc/systemd/system/hals.service
sudo systemctl daemon-reload
echo "    Service installed. To enable auto-start:"
echo "      sudo systemctl enable hals"
echo "    To start manually:"
echo "      sudo systemctl start hals"
echo "    To view logs:"
echo "      journalctl -u hals -f"

# ---- Permissions ----
echo "[6/6] Setting serial port permissions..."
sudo usermod -a -G dialout "$USER"
sudo usermod -a -G gpio    "$USER"

echo ""
echo "=============================================="
echo " Setup complete!"
echo ""
echo " NEXT STEPS:"
echo " 1. Reboot the Pi:    sudo reboot"
echo " 2. Calibrate camera: python3 scripts/calibrate_camera.py"
echo " 3. Generate marker:  python3 scripts/generate_aruco_marker.py"
echo " 4. Test vision:      python3 tests/test_vision_only.py"
echo " 5. Test GPIO:        python3 tests/test_gpio.py"
echo " 6. Test MAVLink:     python3 tests/test_mavlink.py"
echo " 7. Full mission:     python3 main.py --display"
echo "=============================================="
