"""
core/pid_controller.py  —  Stage 6 & 7a: Visual PID alignment + descent
------------------------------------------------------------------------
Stage 6: Lateral PID   — pixel error → lateral velocity command
Stage 7a: Descent PID  — marker area → vertical velocity command
"""
import time
import numpy as np
from utils.logger import get_logger

log = get_logger("PID")


class PIDController:
    """Generic PID with anti-windup and derivative filtering."""

    def __init__(self, kp: float, ki: float, kd: float,
                 output_limit: float = None,
                 derivative_filter_alpha: float = 0.8):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.limit = output_limit
        self.alpha  = derivative_filter_alpha

        self._integral    = 0.0
        self._prev_error  = 0.0
        self._prev_deriv  = 0.0
        self._prev_time   = None

    def reset(self):
        self._integral   = 0.0
        self._prev_error = 0.0
        self._prev_deriv = 0.0
        self._prev_time  = None

    def compute(self, error: float, dt: float = None) -> float:
        now = time.time()
        if dt is None:
            dt = (now - self._prev_time) if self._prev_time else 0.033
        self._prev_time = now

        dt = max(dt, 1e-6)

        p = self.kp * error
        self._integral += error * dt
        i = self.ki * self._integral

        raw_d = (error - self._prev_error) / dt
        # Low-pass filter on derivative
        d_filt = self.alpha * self._prev_deriv + (1 - self.alpha) * raw_d
        self._prev_deriv = d_filt
        d = self.kd * d_filt

        output = p + i + d

        # Anti-windup: clamp integral if output is saturated
        if self.limit:
            if output > self.limit:
                output = self.limit
                self._integral -= error * dt
            elif output < -self.limit:
                output = -self.limit
                self._integral -= error * dt

        self._prev_error = error
        return output


class AlignmentController:
    """
    Stage 6 — Lateral (X/Y) alignment.
    Input : (frame_center - marker_centroid) in pixels
    Output: (vx_cmd, vy_cmd) in m/s
    """

    def __init__(self, cfg: dict):
        pc = cfg["pid"]
        kp = pc["lateral_kp"]
        ki = pc["lateral_ki"]
        kd = pc["lateral_kd"]
        lim = pc["max_lateral_vel"]

        self.pid_x = PIDController(kp, ki, kd, output_limit=lim)
        self.pid_y = PIDController(kp, ki, kd, output_limit=lim)
        self.frame_w = cfg["camera"]["width"]
        self.frame_h = cfg["camera"]["height"]

    def compute(self, centroid_x: float, centroid_y: float
                ) -> tuple[float, float]:
        """
        centroid_x, centroid_y: marker centroid in pixels
        Returns (vx_cmd, vy_cmd) in m/s
        Positive vx = move right, positive vy = move forward
        """
        cx = self.frame_w / 2.0
        cy = self.frame_h / 2.0

        err_x = centroid_x - cx   # positive = marker is right of centre
        err_y = centroid_y - cy   # positive = marker is below centre

        vx = self.pid_x.compute(err_x)
        vy = self.pid_y.compute(err_y)

        log.debug(f"Align err=({err_x:.1f},{err_y:.1f}) "
                  f"cmd=({vx:.3f},{vy:.3f}) m/s")
        return float(vx), float(vy)

    def reset(self):
        self.pid_x.reset()
        self.pid_y.reset()


class DescentController:
    """
    Stage 7a — Vertical descent using ArUco marker area as altitude proxy.
    Larger area = drone is lower = reduce descent rate.
    Output: vz_cmd in m/s (positive = downward)
    """

    def __init__(self, cfg: dict):
        pc = cfg["pid"]
        self.pid_z = PIDController(
            kp  = pc["descent_kp"],
            ki  = pc["descent_ki"],
            kd  = pc["descent_kd"],
            output_limit = pc["max_descent_vel"]
        )
        self.target_area = pc["descent_target_area"]

    def compute(self, marker_area_px: float) -> float:
        """
        marker_area_px: current ArUco bounding box area in pixels²
        Returns vz_cmd in m/s (positive = descend)
        """
        # Error: positive when we're still too high (area too small)
        error = self.target_area - marker_area_px
        vz = self.pid_z.compute(error)
        vz = max(0.0, vz)    # only descend, never climb in this stage
        log.debug(f"Descent area={marker_area_px:.0f} err={error:.0f} "
                  f"vz={vz:.3f} m/s")
        return float(vz)

    def reset(self):
        self.pid_z.reset()
