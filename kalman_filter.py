"""
core/kalman_filter.py  —  Stage 4: Kalman filter (state estimation)
--------------------------------------------------------------------
State vector : [x, y, vx, vy, ax, ay]   (6 dims)
Measurement  : [x, y, vx, vy]           (4 dims)

Fuses ArUco centroid position + LK optical flow velocity.
Predicts platform position even when detection drops out.
"""
import cv2
import numpy as np
from utils.logger import get_logger

log = get_logger("Kalman")


class PlatformKalmanFilter:
    def __init__(self, cfg: dict):
        kc = cfg["kalman"]
        self.kf = cv2.KalmanFilter(6, 4)

        dt = 1.0 / cfg["camera"]["fps"]

        # Transition matrix (constant acceleration model)
        # x_k+1 = F * x_k
        self.kf.transitionMatrix = np.array([
            [1, 0, dt,  0, 0.5*dt*dt,        0],
            [0, 1,  0, dt,         0, 0.5*dt*dt],
            [0, 0,  1,  0,        dt,         0],
            [0, 0,  0,  1,         0,        dt],
            [0, 0,  0,  0,         1,         0],
            [0, 0,  0,  0,         0,         1],
        ], dtype=np.float32)

        # Measurement matrix  z = H * x  → measures [x, y, vx, vy]
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
        ], dtype=np.float32)

        q = kc["process_noise_cov"]
        self.kf.processNoiseCov = np.eye(6, dtype=np.float32) * q

        r = kc["measurement_noise_cov"]
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * r

        p = kc["error_cov_post"]
        self.kf.errorCovPost = np.eye(6, dtype=np.float32) * p

        self.initialized = False

    # ------------------------------------------------------------------
    def init(self, x: float, y: float):
        """Call once when first detection arrives."""
        state = np.zeros((6, 1), dtype=np.float32)
        state[0] = x
        state[1] = y
        self.kf.statePost = state
        self.initialized = True
        log.info(f"Kalman initialized at ({x:.1f}, {y:.1f})")

    # ------------------------------------------------------------------
    def predict(self) -> tuple[float, float]:
        """
        Pure prediction step (call every frame before correct()).
        Returns predicted (x, y) of platform centroid.
        """
        pred = self.kf.predict()
        return float(pred[0]), float(pred[1])

    # ------------------------------------------------------------------
    def correct(self, cx: float, cy: float,
                vx: float = 0.0, vy: float = 0.0
                ) -> tuple[float, float]:
        """
        Correct with measurement.
        cx, cy  — ArUco centroid in pixels
        vx, vy  — LK optical flow velocity in px/frame
        Returns corrected (x, y).
        """
        if not self.initialized:
            self.init(cx, cy)

        meas = np.array([[cx], [cy], [vx], [vy]], dtype=np.float32)
        corrected = self.kf.correct(meas)
        return float(corrected[0]), float(corrected[1])

    # ------------------------------------------------------------------
    def get_velocity(self) -> tuple[float, float]:
        """Returns current estimated velocity (vx, vy) in px/frame."""
        s = self.kf.statePost
        return float(s[2]), float(s[3])

    # ------------------------------------------------------------------
    def get_full_state(self) -> np.ndarray:
        """Returns full 6-element state vector."""
        return self.kf.statePost.flatten()
