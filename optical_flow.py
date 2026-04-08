"""
core/optical_flow.py  —  Stage 3: Velocity estimation via optical flow
----------------------------------------------------------------------
Lucas-Kanade sparse flow on platform corners → platform velocity vector.
Used by the Kalman filter as velocity measurement.
"""
import cv2
import numpy as np
from utils.logger import get_logger

log = get_logger("OpticalFlow")


class OpticalFlowEstimator:
    def __init__(self, cfg: dict):
        fc = cfg["optical_flow"]
        self.lk_params = dict(
            winSize   = tuple(fc["lk_win_size"]),
            maxLevel  = fc["lk_max_level"],
            criteria  = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                         30, 0.01),
        )
        self.corner_params = dict(
            maxCorners   = fc["lk_max_corners"],
            qualityLevel = fc["lk_quality"],
            minDistance  = fc["lk_min_distance"],
            blockSize    = 7,
        )
        self.fb_params = dict(
            pyr_scale  = fc["fb_pyr_scale"],
            levels     = fc["fb_levels"],
            winsize    = fc["fb_winsize"],
            iterations = fc["fb_iterations"],
            poly_n     = fc["fb_poly_n"],
            poly_sigma = fc["fb_poly_sigma"],
            flags      = 0,
        )

        self.prev_gray   = None
        self.prev_pts    = None
        self.vx          = 0.0
        self.vy          = 0.0

    # ------------------------------------------------------------------
    def reset(self):
        self.prev_gray = None
        self.prev_pts  = None
        self.vx = self.vy = 0.0

    # ------------------------------------------------------------------
    def update_lk(self, gray: np.ndarray, roi_mask: np.ndarray = None
                  ) -> tuple[float, float]:
        """
        Lucas-Kanade flow.
        Returns (vx, vy) in pixels/frame — platform velocity.
        """
        if self.prev_gray is None:
            self.prev_gray = gray.copy()
            self.prev_pts  = cv2.goodFeaturesToTrack(
                gray, mask=roi_mask, **self.corner_params)
            return 0.0, 0.0

        if self.prev_pts is None or len(self.prev_pts) < 5:
            self.prev_pts = cv2.goodFeaturesToTrack(
                self.prev_gray, mask=roi_mask, **self.corner_params)
            self.prev_gray = gray.copy()
            return self.vx, self.vy

        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.prev_pts, None, **self.lk_params)

        good_old = self.prev_pts[status == 1]
        good_new = curr_pts[status == 1]

        if len(good_new) < 4:
            self.prev_pts = None
            self.prev_gray = gray.copy()
            return self.vx, self.vy

        displacements = good_new - good_old
        self.vx = float(np.median(displacements[:, 0]))
        self.vy = float(np.median(displacements[:, 1]))

        # Refresh corners every 10 frames
        self.prev_gray = gray.copy()
        self.prev_pts  = good_new.reshape(-1, 1, 2)

        return self.vx, self.vy

    # ------------------------------------------------------------------
    def compute_farneback_magnitude(self, prev_gray: np.ndarray,
                                    curr_gray: np.ndarray) -> float:
        """
        Dense Farneback flow → mean magnitude.
        Used exclusively in Stage 9 (touchdown detection).
        Returns scalar mean flow magnitude in px/frame.
        """
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            **self.fb_params)
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        return float(np.mean(mag)), flow

    # ------------------------------------------------------------------
    def draw_flow(self, frame: np.ndarray, flow: np.ndarray,
                  step: int = 16) -> np.ndarray:
        """Draw dense flow vectors on frame (debug visualisation)."""
        vis = frame.copy()
        h, w = frame.shape[:2]
        y, x = np.mgrid[step//2:h:step, step//2:w:step]
        fx = flow[y, x, 0]
        fy = flow[y, x, 1]
        for i in range(len(x.ravel())):
            px = int(x.ravel()[i])
            py = int(y.ravel()[i])
            ex = int(px + fx.ravel()[i] * 3)
            ey = int(py + fy.ravel()[i] * 3)
            cv2.arrowedLine(vis, (px, py), (ex, ey),
                            (0, 200, 255), 1, tipLength=0.3)
        return vis
