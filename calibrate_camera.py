"""
scripts/calibrate_camera.py
----------------------------
Run this ONCE before deploying to get accurate camera intrinsics.
Uses a printed checkerboard (9x6 inner corners, 25mm squares).

Usage:
    python3 scripts/calibrate_camera.py --squares 9 6 --size 0.025

Output: prints fx, fy, cx, cy, dist_coeffs to paste into config.yaml
"""
import cv2
import numpy as np
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))


def calibrate(cols: int, rows: int, square_m: float, cam_idx: int):
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                30, 0.001)

    obj_p = np.zeros((rows * cols, 3), np.float32)
    obj_p[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m

    obj_points = []
    img_points = []

    cap = cv2.VideoCapture(cam_idx)
    print(f"Calibration: show checkerboard ({cols}x{rows}) to camera.")
    print("Press SPACE to capture frame, Q to finish and compute.")

    captured = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(
            gray, (cols, rows), None)

        vis = frame.copy()
        if found:
            corners2 = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1), criteria)
            cv2.drawChessboardCorners(vis, (cols, rows), corners2, found)
            cv2.putText(vis, f"Found! Captures: {captured}  SPACE=save",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)
        else:
            cv2.putText(vis, "Checkerboard not found",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2)

        cv2.imshow("Calibration", vis)
        key = cv2.waitKey(30) & 0xFF

        if key == ord(" ") and found:
            obj_points.append(obj_p)
            img_points.append(corners2)
            captured += 1
            print(f"  Captured {captured} frames")

        if key == ord("q") or captured >= 30:
            break

    cap.release()
    cv2.destroyAllWindows()

    if captured < 10:
        print("Not enough frames — need at least 10. Re-run.")
        return

    print(f"\nComputing calibration from {captured} frames...")
    h, w = gray.shape
    ret, K, D, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, (w, h), None, None)

    print(f"\nReprojection error: {ret:.4f} px  (should be < 0.5)")
    print("\n--- Paste into config/config.yaml ---")
    print(f"  fx: {K[0,0]:.2f}")
    print(f"  fy: {K[1,1]:.2f}")
    print(f"  cx: {K[0,2]:.2f}")
    print(f"  cy: {K[1,2]:.2f}")
    print(f"  dist_coeffs: [{', '.join(f'{v:.6f}' for v in D.flatten()[:5])}]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--squares", nargs=2, type=int, default=[9, 6],
                   metavar=("COLS", "ROWS"))
    p.add_argument("--size", type=float, default=0.025,
                   help="Square size in metres")
    p.add_argument("--cam", type=int, default=0)
    args = p.parse_args()
    calibrate(args.squares[0], args.squares[1], args.size, args.cam)
