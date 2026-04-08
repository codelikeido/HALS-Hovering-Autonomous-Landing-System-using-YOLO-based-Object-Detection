"""
core/fault_detector.py  —  Stage 8: Fault detection & fail-safe logic
----------------------------------------------------------------------
Monitors detection confidence and sensor health.
Triggers abort → hover or go-around on failure.
"""
from enum import Enum, auto
from utils.logger import get_logger

log = get_logger("FaultDetector")


class SystemState(Enum):
    IDLE          = auto()
    SEARCHING     = auto()   # looking for platform
    DESCENDING    = auto()   # active descent
    FINAL_DESCENT = auto()   # < 3m altitude, touchdown imminent
    TOUCHDOWN     = auto()   # confirmed on platform
    ABORT         = auto()   # abort in progress
    ERROR         = auto()


class FaultDetector:
    def __init__(self, cfg: dict):
        fd = cfg["fault_detection"]
        self.max_lost_frames    = fd["max_lost_frames"]
        self.min_confidence     = fd["min_detection_confidence"]
        self.max_abort_altitude = fd["max_abort_altitude_m"]

        self._lost_frames  = 0
        self._state        = SystemState.IDLE
        self._abort_reason = ""

    # ------------------------------------------------------------------
    @property
    def state(self) -> SystemState:
        return self._state

    @property
    def abort_reason(self) -> str:
        return self._abort_reason

    # ------------------------------------------------------------------
    def update(self, detected: bool, confidence: float,
               altitude_m: float = None) -> SystemState:
        """
        Call every frame.
        detected   : True if platform found this frame
        confidence : detection confidence 0-1
        altitude_m : current altitude from FC (optional)
        """
        if self._state in (SystemState.ABORT, SystemState.ERROR,
                           SystemState.TOUCHDOWN):
            return self._state

        # --- Lost frame counter ---
        if not detected or confidence < self.min_confidence:
            self._lost_frames += 1
            log.debug(f"Lost frame #{self._lost_frames}")
        else:
            self._lost_frames = 0

        # --- Altitude safety check ---
        if altitude_m is not None and altitude_m > self.max_abort_altitude:
            self._trigger_abort(
                f"Altitude {altitude_m:.1f}m > max "
                f"{self.max_abort_altitude}m")
            return self._state

        # --- Lost-frames abort ---
        if self._lost_frames >= self.max_lost_frames:
            self._trigger_abort(
                f"Platform lost for {self._lost_frames} frames")
            return self._state

        # --- State progression ---
        if detected and self._state == SystemState.SEARCHING:
            self._state = SystemState.DESCENDING
            log.info("State → DESCENDING")

        if (altitude_m is not None and altitude_m < 3.0
                and self._state == SystemState.DESCENDING):
            self._state = SystemState.FINAL_DESCENT
            log.info("State → FINAL_DESCENT")

        return self._state

    # ------------------------------------------------------------------
    def set_state(self, state: SystemState):
        log.info(f"State → {state.name}")
        self._state = state

    # ------------------------------------------------------------------
    def _trigger_abort(self, reason: str):
        self._abort_reason = reason
        self._state = SystemState.ABORT
        log.error(f"ABORT: {reason}")

    # ------------------------------------------------------------------
    def reset(self):
        self._lost_frames  = 0
        self._state        = SystemState.IDLE
        self._abort_reason = ""
