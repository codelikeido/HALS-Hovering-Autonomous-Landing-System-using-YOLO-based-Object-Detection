"""
core/touchdown_detector.py  —  Stage 7b + Stage 9
--------------------------------------------------
Stage 7b : Dense Farneback flow divergence → wind / disturbance estimate
Stage 9  : Touchdown confirmation via:
             - Mean flow magnitude (primary)
             - ArUco area rate-of-change (secondary)
             - GPIO contact sensor (hardware failsafe)
"""
import cv2
import numpy as np
from utils.logger import get_logger

log = get_logger("Touchdown")

try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False
    log.warning("RPi.GPIO not available — running in simulation mode")


class TouchdownDetector:
    def __init__(self, cfg: dict):
        td = cfg["touchdown"]
        self.flow_threshold   = td["flow_threshold"]
        self.area_delta_thr   = td["area_delta_threshold"]
        self.confirm_frames   = td["confirm_frames"]
        self.gpio_pin         = td["contact_gpio_pin"]
        self.gpio_enabled     = td["gpio_enabled"]

        fb = cfg["optical_flow"]
        self.fb_params = dict(
            pyr_scale  = fb["fb_pyr_scale"],
            levels     = fb["fb_levels"],
            winsize    = fb["fb_winsize"],
            iterations = fb["fb_iterations"],
            poly_n     = fb["fb_poly_n"],
            poly_sigma = fb["fb_poly_sigma"],
            flags      = 0,
        )

        self._confirm_count = 0
        self._prev_area     = None
        self.confirmed      = False

        # GPIO setup
        if self.gpio_enabled and GPIO_AVAILABLE:
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.gpio_pin, GPIO.IN,
                       pull_up_down=GPIO.PUD_UP)
            log.info(f"GPIO contact sensor on BCM pin {self.gpio_pin}")

    # ------------------------------------------------------------------
    def check(self, prev_gray: np.ndarray,
              curr_gray: np.ndarray,
              marker_area_px: float = None) -> bool:
        """
        Call every frame during final descent.
        Returns True when touchdown is confirmed.
        """
        if self.confirmed:
            return True

        # ---- Method 1: Dense optical flow magnitude ----
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None, **self.fb_params)
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mean_mag = float(np.mean(mag))
        flow_ok = mean_mag < self.flow_threshold

        # ---- Method 2: Marker area rate of change ----
        area_ok = True
        if marker_area_px is not None and self._prev_area is not None:
            delta = abs(marker_area_px - self._prev_area)
            area_ok = delta < self.area_delta_thr
        if marker_area_px is not None:
            self._prev_area = marker_area_px

        # ---- Method 3: GPIO contact sensor ----
        gpio_triggered = False
        if self.gpio_enabled and GPIO_AVAILABLE:
            gpio_triggered = (GPIO.input(self.gpio_pin) == GPIO.LOW)

        # ---- Decision ----
        vision_ok = flow_ok and area_ok

        log.debug(
            f"TD check | flow={mean_mag:.2f}px/fr "
            f"flow_ok={flow_ok} area_ok={area_ok} "
            f"gpio={gpio_triggered} count={self._confirm_count}")

        if vision_ok:
            self._confirm_count += 1
        else:
            self._confirm_count = 0   # reset on bounce

        if self._confirm_count >= self.confirm_frames or gpio_triggered:
            self.confirmed = True
            log.info(
                f"TOUCHDOWN CONFIRMED — "
                f"flow={mean_mag:.2f} gpio={gpio_triggered}")
            return True

        return False

    # ------------------------------------------------------------------
    def compute_wind_disturbance(self, prev_gray: np.ndarray,
                                 curr_gray: np.ndarray,
                                 platform_mask: np.ndarray = None
                                 ) -> tuple[float, float]:
        """
        Stage 7b — dense flow on background (not platform).
        Returns (wind_vx, wind_vy) in px/frame as disturbance estimate.
        """
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None, **self.fb_params)

        # Invert platform mask to get background region
        if platform_mask is not None:
            bg = np.logical_not(platform_mask > 0)
            fx = flow[..., 0][bg]
            fy = flow[..., 1][bg]
        else:
            fx = flow[..., 0].ravel()
            fy = flow[..., 1].ravel()

        if len(fx) == 0:
            return 0.0, 0.0

        wind_vx = float(np.mean(fx))
        wind_vy = float(np.mean(fy))
        return wind_vx, wind_vy

    # ------------------------------------------------------------------
    def reset(self):
        self._confirm_count = 0
        self._prev_area     = None
        self.confirmed      = False

    # ------------------------------------------------------------------
    def cleanup(self):
        if self.gpio_enabled and GPIO_AVAILABLE:
            GPIO.cleanup()
