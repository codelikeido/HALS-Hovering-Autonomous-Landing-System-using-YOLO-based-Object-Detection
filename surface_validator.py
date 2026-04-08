"""
core/surface_validator.py  —  Stage 5: Surface validation
----------------------------------------------------------
Checks if the detected platform surface is:
  1. Flat enough   (slope via Sobel normal estimation)
  2. Large enough  (contour area threshold)
  3. Not distorted (ellipse aspect ratio)

Returns a ValidationResult with pass/fail and reason.
"""
import cv2
import numpy as np
from utils.logger import get_logger

log = get_logger("SurfaceValidator")


class ValidationResult:
    def __init__(self):
        self.valid         = True
        self.reason        = "OK"
        self.slope_deg     = 0.0
        self.contour_area  = 0.0
        self.aspect_ratio  = 1.0


class SurfaceValidator:
    def __init__(self, cfg: dict):
        sv = cfg["surface_validation"]
        self.max_slope        = sv["max_slope_deg"]
        self.min_area         = sv["min_contour_area"]
        self.max_aspect       = sv["max_aspect_ratio"]

    # ------------------------------------------------------------------
    def validate(self, frame_gray: np.ndarray,
                 aruco_corners: np.ndarray = None) -> ValidationResult:
        result = ValidationResult()

        # --- 1. Slope estimation via Sobel surface normals ---
        blurred = cv2.GaussianBlur(frame_gray, (7, 7), 0)
        sobelx  = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=5)
        sobely  = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=5)

        # If ArUco ROI available, measure slope only inside marker area
        if aruco_corners is not None:
            mask = np.zeros_like(frame_gray)
            pts  = aruco_corners.astype(np.int32)
            cv2.fillConvexPoly(mask, pts, 255)
            sx_roi = sobelx[mask > 0]
            sy_roi = sobely[mask > 0]
        else:
            sx_roi = sobelx.ravel()
            sy_roi = sobely.ravel()

        if len(sx_roi) > 0:
            mean_sx = float(np.mean(np.abs(sx_roi)))
            mean_sy = float(np.mean(np.abs(sy_roi)))
            slope_px = np.sqrt(mean_sx**2 + mean_sy**2)
            # Map px gradient to approx degrees (rough heuristic)
            slope_deg = float(np.degrees(np.arctan(slope_px / 255.0)))
            result.slope_deg = slope_deg
            if slope_deg > self.max_slope:
                result.valid  = False
                result.reason = (f"Surface too steep: {slope_deg:.1f}° "
                                 f"> {self.max_slope}°")
                log.warning(result.reason)
                return result

        # --- 2. Contour area check ---
        if aruco_corners is not None:
            area = float(cv2.contourArea(aruco_corners.astype(np.float32)))
            result.contour_area = area
            if area < self.min_area:
                result.valid  = False
                result.reason = (f"Platform too small in frame: "
                                 f"{area:.0f}px² < {self.min_area}px²")
                log.warning(result.reason)
                return result

            # --- 3. Ellipse aspect ratio check ---
            if len(aruco_corners) >= 5:
                ellipse = cv2.fitEllipse(aruco_corners.astype(np.float32))
                minor, major = sorted([ellipse[1][0], ellipse[1][1]])
                ratio = major / (minor + 1e-9)
                result.aspect_ratio = ratio
                if ratio > self.max_aspect:
                    result.valid  = False
                    result.reason = (f"Platform tilt (aspect {ratio:.2f} "
                                     f"> {self.max_aspect})")
                    log.warning(result.reason)
                    return result

        log.debug(f"Surface valid | slope={result.slope_deg:.1f}° "
                  f"area={result.contour_area:.0f}px²")
        return result
