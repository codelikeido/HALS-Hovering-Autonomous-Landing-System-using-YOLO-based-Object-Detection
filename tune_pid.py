"""
scripts/tune_pid.py
--------------------
Live PID tuning tool.
Shows the camera feed with lateral alignment error and PID output bars.
Adjust Kp/Ki/Kd with keyboard — no drone needed.

Controls:
    P / p  →  increase / decrease Kp  by 0.001
    I / i  →  increase / decrease Ki  by 0.0001
    D / d  →  increase / decrease Kd  by 0.001
    R      →  reset PID integral
    Q      →  quit and print final values

Usage:
    python3 scripts/tune_pid.py
"""
import sys
import cv2
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config_loader import load_config
from utils.logger import get_logger
from core.detector import PlatformDetector
from core.pid_controller import AlignmentController, PIDController

log = get_logger("TunePID")


def draw_bar(frame, label, value, max_val, x, y, w=150, h=12, color=(0,200,255)):
    pct   = min(abs(value) / max_val, 1.0)
    filled = int(w * pct)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 50, 50), -1)
    cv2.rectangle(frame, (x, y), (x + filled, y + h), color, -1)
    cv2.putText(frame, f"{label}: {value:.4f}",
                (x, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (220, 220, 220), 1)


def run():
    cfg = load_config()
    detector  = PlatformDetector(cfg)
    align_pid = AlignmentController(cfg)

    kp = cfg["pid"]["lateral_kp"]
    ki = cfg["pid"]["lateral_ki"]
    kd = cfg["pid"]["lateral_kd"]

    cap = cv2.VideoCapture(cfg["camera"].get("index", 0))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  cfg["camera"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera"]["height"])

    W = cfg["camera"]["width"]
    H = cfg["camera"]["height"]

    log.info("PID Tuner started. See window for controls.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        det  = detector.detect(frame, gray)

        vx = vy = 0.0
        err_x = err_y = 0.0

        if det.aruco_found:
            cx, cy = det.aruco_centroid
            err_x = cx - W / 2.0
            err_y = cy - H / 2.0
            # Rebuild PID with current tuning values
            align_pid.pid_x.kp = kp; align_pid.pid_x.ki = ki; align_pid.pid_x.kd = kd
            align_pid.pid_y.kp = kp; align_pid.pid_y.ki = ki; align_pid.pid_y.kd = kd
            vx, vy = align_pid.compute(cx, cy)

        vis = detector.draw(frame, det)

        # Draw crosshair
        cv2.line(vis, (W//2 - 20, H//2), (W//2 + 20, H//2), (200,200,200), 1)
        cv2.line(vis, (W//2, H//2 - 20), (W//2, H//2 + 20), (200,200,200), 1)

        # Param panel
        panel_y = 40
        params = [
            (f"Kp = {kp:.4f}  [P/p]", (0, 220, 200)),
            (f"Ki = {ki:.5f}  [I/i]", (200, 200, 0)),
            (f"Kd = {kd:.4f}  [D/d]", (200, 100, 255)),
        ]
        for i, (txt, col) in enumerate(params):
            cv2.putText(vis, txt, (8, panel_y + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)

        # Error / output bars
        draw_bar(vis, "err_x", err_x, W/2,    8, H - 90, color=(0,200,255))
        draw_bar(vis, "err_y", err_y, H/2,    8, H - 68, color=(0,200,255))
        draw_bar(vis, "vx",    vx,    1.5,    8, H - 46, color=(0,255,100))
        draw_bar(vis, "vy",    vy,    1.5,    8, H - 24, color=(0,255,100))

        cv2.imshow("PID Tuner (Q=quit, R=reset)", vis)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("P"):
            kp += 0.001
        elif key == ord("p"):
            kp = max(0.0, kp - 0.001)
        elif key == ord("I"):
            ki += 0.0001
        elif key == ord("i"):
            ki = max(0.0, ki - 0.0001)
        elif key == ord("D"):
            kd += 0.001
        elif key == ord("d"):
            kd = max(0.0, kd - 0.001)
        elif key == ord("r"):
            align_pid.reset()
            log.info("PID integral reset")

    cap.release()
    cv2.destroyAllWindows()

    print("\n--- Final tuned values (paste into config/config.yaml) ---")
    print(f"  lateral_kp: {kp:.4f}")
    print(f"  lateral_ki: {ki:.5f}")
    print(f"  lateral_kd: {kd:.4f}")


if __name__ == "__main__":
    run()
