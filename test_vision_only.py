"""
tests/test_vision_only.py
--------------------------
Tests all vision stages (1-9) using a webcam or video file.
Does NOT connect to any flight controller.
Safe to run on any laptop/PC.

Usage:
    python3 tests/test_vision_only.py
    python3 tests/test_vision_only.py --video path/to/video.mp4
"""
import sys
import time
import cv2
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config_loader import load_config
from utils.logger import get_logger
from utils.hud import draw_hud
from core.camera           import CameraHandler
from core.detector         import PlatformDetector
from core.optical_flow     import OpticalFlowEstimator
from core.kalman_filter    import PlatformKalmanFilter
from core.surface_validator import SurfaceValidator
from core.pid_controller   import AlignmentController, DescentController
from core.touchdown_detector import TouchdownDetector
from core.fault_detector   import FaultDetector, SystemState

log = get_logger("TestVision")


def run(video_path: str = None):
    cfg = load_config()
    cfg["touchdown"]["gpio_enabled"] = False   # no GPIO in test

    detector    = PlatformDetector(cfg)
    flow_est    = OpticalFlowEstimator(cfg)
    kalman      = PlatformKalmanFilter(cfg)
    validator   = SurfaceValidator(cfg)
    align_pid   = AlignmentController(cfg)
    descent_pid = DescentController(cfg)
    td_det      = TouchdownDetector(cfg)
    fault       = FaultDetector(cfg)
    fault.set_state(SystemState.DESCENDING)

    if video_path:
        cap = cv2.VideoCapture(video_path)
        log.info(f"Playing video: {video_path}")
    else:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  cfg["camera"]["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera"]["height"])
        log.info("Using webcam — hold ArUco marker (ID 42) in front")

    ret, frame = cap.read()
    if not ret:
        log.error("Cannot open video source")
        return

    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    flow_mag  = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        det = detector.detect(frame, gray)

        roi_mask = None
        if det.aruco_found:
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.fillConvexPoly(mask, det.aruco_corners.astype(np.int32), 255)
            roi_mask = mask

        vx_flow, vy_flow = flow_est.update_lk(gray, roi_mask)

        if det.aruco_found:
            kx, ky = kalman.correct(
                det.aruco_centroid[0], det.aruco_centroid[1],
                vx_flow, vy_flow)
        else:
            kx, ky = kalman.predict()

        vx_cmd = vy_cmd = vz_cmd = 0.0
        lateral_err = (0.0, 0.0)

        if det.aruco_found:
            cx, cy = det.aruco_centroid
            lateral_err = (
                cx - cfg["camera"]["width"]  / 2.0,
                cy - cfg["camera"]["height"] / 2.0)
            vx_cmd, vy_cmd = align_pid.compute(cx, cy)
            vz_cmd = descent_pid.compute(det.aruco_area_px)

        wind_vx, wind_vy = td_det.compute_wind_disturbance(
            prev_gray, gray, roi_mask)

        flow_mag, _ = flow_est.compute_farneback_magnitude(prev_gray, gray)

        state = fault.update(
            det.aruco_found or det.yolo_found,
            det.confidence)

        if td_det.check(prev_gray, gray, det.aruco_area_px):
            fault.set_state(SystemState.TOUCHDOWN)
            log.info("TOUCHDOWN CONFIRMED (vision test)")

        vis = detector.draw(frame, det)
        vis = draw_hud(
            vis, state, 5.0, flow_mag,
            lateral_err, vx_cmd, vy_cmd, vz_cmd,
            td_det._confirm_count,
            cfg["touchdown"]["confirm_frames"])

        # Extra debug info
        cv2.putText(vis,
            f"Kalman: ({kx:.1f}, {ky:.1f})  "
            f"Wind: ({wind_vx:.2f}, {wind_vy:.2f})",
            (8, vis.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4,
            (150, 200, 150), 1)

        cv2.imshow("HALS Vision Test", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        prev_gray = gray.copy()

    cap.release()
    cv2.destroyAllWindows()
    td_det.cleanup()
    log.info("Test complete")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--video", default=None)
    args = p.parse_args()
    run(args.video)
