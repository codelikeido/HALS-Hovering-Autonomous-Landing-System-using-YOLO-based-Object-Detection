"""
main.py  —  HALS Master Mission Loop
=====================================
Integrates all 9 stages:
  1  Camera input & preprocessing
  2  Platform detection (YOLO + ArUco)
  3  Optical flow velocity estimation
  4  Kalman filter state estimation
  5  Surface validation
  6  Visual PID lateral alignment
  7a Descent control via marker area
  7b Wind / disturbance compensation
  8  Fault detection & fail-safe
  9  Touchdown confirmation & motor shutdown

Run on Raspberry Pi:
    python3 main.py

Run in simulation (no FC, no GPIO):
    python3 main.py --sim
"""

import argparse
import sys
import time
import cv2
import numpy as np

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
from core.flight_controller import FlightController

log = get_logger("Main")


def parse_args():
    p = argparse.ArgumentParser(description="HALS Autonomous Landing System")
    p.add_argument("--sim",      action="store_true",
                   help="Simulation mode (no real FC / GPIO)")
    p.add_argument("--config",   default=None,
                   help="Path to config YAML (default: config/config.yaml)")
    p.add_argument("--display",  action="store_true",
                   help="Show live HUD window (needs display)")
    p.add_argument("--no-fly",   action="store_true",
                   help="Vision-only run, no MAVLink commands sent")
    return p.parse_args()


# ======================================================================
def main():
    args = parse_args()
    cfg  = load_config(args.config)

    log.info("=" * 60)
    log.info("HALS — High-Speed Adaptive Landing System")
    log.info(f"  Sim mode : {args.sim}")
    log.info(f"  Display  : {args.display}")
    log.info("=" * 60)

    # ---- Instantiate all modules ----
    cam      = CameraHandler(cfg)
    detector = PlatformDetector(cfg)
    flow_est = OpticalFlowEstimator(cfg)
    kalman   = PlatformKalmanFilter(cfg)
    validator = SurfaceValidator(cfg)
    align_pid = AlignmentController(cfg)
    descent_pid = DescentController(cfg)
    td_det   = TouchdownDetector(cfg)
    fault    = FaultDetector(cfg)
    fc       = FlightController(cfg)

    # Override connection if sim flag set
    if args.sim:
        cfg["mavlink"]["connection_string"] = "udp:127.0.0.1:14550"
        cfg["touchdown"]["gpio_enabled"]     = False

    # ---- Video writer (optional) ----
    writer = None
    if cfg["logging"].get("save_video"):
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(
            cfg["logging"]["video_path"], fourcc,
            cfg["camera"]["fps"],
            (cfg["camera"]["width"], cfg["camera"]["height"]))

    try:
        # ---- Open camera ----
        cam.open()
        frame_bgr, frame_gray = cam.read()
        prev_gray = frame_gray.copy()

        # ---- Connect to FC ----
        if not args.no_fly:
            fc.connect()

        fault.set_state(SystemState.SEARCHING)

        # ---- Telemetry state ----
        flow_mag    = 0.0
        vx_cmd      = 0.0
        vy_cmd      = 0.0
        vz_cmd      = 0.0
        lateral_err = (0.0, 0.0)
        altitude    = 0.0

        log.info("Mission loop started. Press Q to abort.")

        # ==============================================================
        # MAIN LOOP
        # ==============================================================
        while True:
            loop_start = time.time()

            # ----------------------------------------------------------
            # STAGE 1: Capture frame
            # ----------------------------------------------------------
            frame_bgr, frame_gray = cam.read()

            # ----------------------------------------------------------
            # STAGE 2: Detect platform + ArUco
            # ----------------------------------------------------------
            det = detector.detect(frame_bgr, frame_gray)

            # ----------------------------------------------------------
            # STAGE 3: Optical flow velocity (LK)
            # ----------------------------------------------------------
            roi_mask = None
            if det.aruco_found:
                mask = np.zeros(frame_gray.shape, dtype=np.uint8)
                pts  = det.aruco_corners.astype(np.int32)
                cv2.fillConvexPoly(mask, pts, 255)
                roi_mask = mask

            vx_flow, vy_flow = flow_est.update_lk(frame_gray, roi_mask)

            # ----------------------------------------------------------
            # STAGE 4: Kalman filter correction
            # ----------------------------------------------------------
            if det.aruco_found:
                cx, cy = det.aruco_centroid
                kx, ky = kalman.correct(cx, cy, vx_flow, vy_flow)
            else:
                kx, ky = kalman.predict()

            # ----------------------------------------------------------
            # STAGE 5: Surface validation (check once per 10 frames)
            # ----------------------------------------------------------
            surface_ok = True
            if det.aruco_found and (int(time.time() * 10) % 10 == 0):
                val_result = validator.validate(
                    frame_gray, det.aruco_corners)
                surface_ok = val_result.valid
                if not surface_ok:
                    log.warning(f"Surface invalid: {val_result.reason}")

            # ----------------------------------------------------------
            # STAGE 7b: Wind / disturbance estimate
            # ----------------------------------------------------------
            wind_vx, wind_vy = td_det.compute_wind_disturbance(
                prev_gray, frame_gray, roi_mask)

            # ----------------------------------------------------------
            # STAGE 8: Fault detection — get current state
            # ----------------------------------------------------------
            if not args.no_fly:
                altitude = fc.get_altitude()

            state = fault.update(
                detected   = det.aruco_found or det.yolo_found,
                confidence = det.confidence,
                altitude_m = altitude)

            # ----------------------------------------------------------
            # STATE MACHINE — compute commands
            # ----------------------------------------------------------
            vx_cmd = vy_cmd = vz_cmd = 0.0

            if state == SystemState.ABORT:
                if not args.no_fly:
                    fc.go_around()
                fault.reset()
                align_pid.reset()
                descent_pid.reset()
                td_det.reset()
                log.warning(f"Abort: {fault.abort_reason}")

            elif state in (SystemState.DESCENDING,
                           SystemState.FINAL_DESCENT):
                if det.aruco_found and surface_ok:
                    # STAGE 6: Lateral alignment PID
                    cx, cy = det.aruco_centroid
                    lateral_err = (
                        cx - cfg["camera"]["width"]  / 2.0,
                        cy - cfg["camera"]["height"] / 2.0)
                    vx_cmd, vy_cmd = align_pid.compute(cx, cy)

                    # Add wind compensation
                    vx_cmd -= wind_vx * 0.01
                    vy_cmd -= wind_vy * 0.01

                    # STAGE 7a: Descent PID
                    vz_cmd = descent_pid.compute(det.aruco_area_px)

                    if not args.no_fly:
                        fc.send_lateral_command(
                            vx_cmd, vy_cmd, vz_cmd)

            elif state == SystemState.TOUCHDOWN:
                if not args.no_fly:
                    fc.motor_shutdown()
                log.info("Mission complete — motors disarmed.")
                break

            # ----------------------------------------------------------
            # STAGE 9: Touchdown detection (always running in descent)
            # ----------------------------------------------------------
            if state in (SystemState.DESCENDING,
                         SystemState.FINAL_DESCENT):
                flow_mag, _ = flow_est.compute_farneback_magnitude(
                    prev_gray, frame_gray)
                if td_det.check(prev_gray, frame_gray,
                                det.aruco_area_px):
                    fault.set_state(SystemState.TOUCHDOWN)

            # ----------------------------------------------------------
            # Annotate and display
            # ----------------------------------------------------------
            vis = detector.draw(frame_bgr, det)
            vis = draw_hud(
                vis, state, altitude, flow_mag,
                lateral_err, vx_cmd, vy_cmd, vz_cmd,
                td_det._confirm_count,
                cfg["touchdown"]["confirm_frames"],
                fault.abort_reason)

            if writer:
                writer.write(vis)

            if args.display:
                cv2.imshow("HALS", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    log.info("Manual abort by operator")
                    if not args.no_fly:
                        fc.hover()
                    break

            # Update prev frame
            prev_gray = frame_gray.copy()

            # Log loop timing
            elapsed = time.time() - loop_start
            log.debug(f"Loop {elapsed*1000:.1f}ms "
                      f"({1/elapsed:.0f} fps)")

    except KeyboardInterrupt:
        log.info("KeyboardInterrupt — hovering")
        if not args.no_fly and fc.vehicle:
            fc.hover()

    except Exception as e:
        log.exception(f"Unhandled error: {e}")
        if not args.no_fly and fc.vehicle:
            fc.hover()

    finally:
        cam.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        td_det.cleanup()
        fc.close()
        log.info("Shutdown complete.")


if __name__ == "__main__":
    main()
