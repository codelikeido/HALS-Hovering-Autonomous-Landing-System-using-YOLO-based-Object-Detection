"""
utils/hud.py  —  HUD overlay for debug visualisation
-----------------------------------------------------
Draws all telemetry, state and detection info onto a frame.
"""
import cv2
import numpy as np
from core.fault_detector import SystemState


STATE_COLORS = {
    SystemState.IDLE:          (180, 180, 180),
    SystemState.SEARCHING:     (255, 200,   0),
    SystemState.DESCENDING:    (0,   200, 255),
    SystemState.FINAL_DESCENT: (0,   140, 255),
    SystemState.TOUCHDOWN:     (0,   230,  80),
    SystemState.ABORT:         (0,    40, 220),
    SystemState.ERROR:         (0,    40, 220),
}


def draw_hud(frame: np.ndarray,
             state: SystemState,
             altitude: float,
             flow_mag: float,
             lateral_err: tuple,
             vx_cmd: float,
             vy_cmd: float,
             vz_cmd: float,
             confirm_count: int,
             confirm_total: int,
             abort_reason: str = "") -> np.ndarray:

    vis = frame.copy()
    h, w = vis.shape[:2]
    color = STATE_COLORS.get(state, (255, 255, 255))

    # --- State banner ---
    cv2.rectangle(vis, (0, 0), (w, 32), (20, 20, 20), -1)
    cv2.putText(vis, f"  STATE: {state.name}",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, color, 2, cv2.LINE_AA)

    if abort_reason:
        cv2.putText(vis, abort_reason,
                    (w//2, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 50, 240), 1, cv2.LINE_AA)

    # --- Frame centre crosshair ---
    cx, cy = w // 2, h // 2
    cv2.line(vis, (cx - 20, cy), (cx + 20, cy), (200, 200, 200), 1)
    cv2.line(vis, (cx, cy - 20), (cx, cy + 20), (200, 200, 200), 1)

    # --- Telemetry panel ---
    lines = [
        f"Alt:   {altitude:.1f} m",
        f"Flow:  {flow_mag:.2f} px/fr",
        f"ErrX:  {lateral_err[0]:.1f}px",
        f"ErrY:  {lateral_err[1]:.1f}px",
        f"Vx:    {vx_cmd:.3f} m/s",
        f"Vy:    {vy_cmd:.3f} m/s",
        f"Vz:    {vz_cmd:.3f} m/s",
    ]
    for i, txt in enumerate(lines):
        cv2.putText(vis, txt,
                    (8, 55 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (220, 220, 220), 1, cv2.LINE_AA)

    # --- Touchdown progress bar ---
    bar_x, bar_y, bar_w, bar_h = w - 110, h - 30, 100, 12
    filled = int(bar_w * confirm_count / max(confirm_total, 1))
    cv2.rectangle(vis, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (60, 60, 60), -1)
    cv2.rectangle(vis, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h),
                  (0, 220, 80), -1)
    cv2.putText(vis, "TD confirm",
                (bar_x, bar_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)

    return vis
