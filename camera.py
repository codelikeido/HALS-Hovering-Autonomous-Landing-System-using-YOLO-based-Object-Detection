"""
core/camera.py  —  Stage 1: Camera input & preprocessing
---------------------------------------------------------
Wraps OpenCV VideoCapture (or PiCamera2 on Pi).
Provides undistorted, resized frames on demand.
"""
import cv2
import numpy as np
from utils.config_loader import load_config, get_camera_matrix, get_dist_coeffs
from utils.logger import get_logger

log = get_logger("Camera")


class CameraHandler:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.cam_cfg = cfg["camera"]
        self.w = self.cam_cfg["width"]
        self.h = self.cam_cfg["height"]
        self.K = get_camera_matrix(cfg)
        self.D = get_dist_coeffs(cfg)

        # Precompute undistortion maps (faster than undistort() per frame)
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K, self.D, None, self.K,
            (self.w, self.h), cv2.CV_16SC2)

        self.cap = None
        self._use_picamera = False

    # ------------------------------------------------------------------
    def open(self):
        """Try PiCamera2 first, fall back to cv2.VideoCapture."""
        try:
            from picamera2 import Picamera2
            self.picam = Picamera2()
            config = self.picam.create_preview_configuration(
                main={"size": (self.w, self.h), "format": "BGR888"})
            self.picam.configure(config)
            self.picam.start()
            self._use_picamera = True
            log.info("PiCamera2 opened")
        except Exception:
            idx = self.cam_cfg.get("index", 0)
            self.cap = cv2.VideoCapture(idx)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)
            self.cap.set(cv2.CAP_PROP_FPS, self.cam_cfg["fps"])
            if not self.cap.isOpened():
                raise RuntimeError(f"Cannot open camera index {idx}")
            log.info(f"cv2.VideoCapture opened (index {idx})")

    # ------------------------------------------------------------------
    def read(self):
        """
        Returns (frame_bgr, frame_gray, frame_undist_bgr)
        All are (H, W) / (H, W, 3) numpy arrays.
        """
        if self._use_picamera:
            raw = self.picam.capture_array()
        else:
            ret, raw = self.cap.read()
            if not ret:
                raise RuntimeError("Frame capture failed")

        # Resize if needed
        if raw.shape[:2] != (self.h, self.w):
            raw = cv2.resize(raw, (self.w, self.h))

        # Undistort
        undist = cv2.remap(raw, self.map1, self.map2, cv2.INTER_LINEAR)

        gray = cv2.cvtColor(undist, cv2.COLOR_BGR2GRAY)
        return undist, gray

    # ------------------------------------------------------------------
    def release(self):
        if self._use_picamera:
            self.picam.stop()
        elif self.cap:
            self.cap.release()
        log.info("Camera released")
