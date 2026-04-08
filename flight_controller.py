"""
core/flight_controller.py  —  MAVLink / DroneKit interface
-----------------------------------------------------------
Sends velocity commands and reads telemetry from Pixhawk via MAVLink.
All velocity commands are in NED frame (North-East-Down).
"""
import time
import math
from utils.logger import get_logger

log = get_logger("FlightCtrl")

try:
    from dronekit import connect, VehicleMode, LocationGlobalRelative
    from pymavlink import mavutil
    DRONEKIT_AVAILABLE = True
except ImportError:
    DRONEKIT_AVAILABLE = False
    log.warning("dronekit not available — running in SIM mode")


class FlightController:
    def __init__(self, cfg: dict):
        mc = cfg["mavlink"]
        self.conn_str  = mc["connection_string"]
        self.baud      = mc["baud_rate"]
        self.hb_timeout = mc["heartbeat_timeout"]
        self.vehicle   = None
        self._sim_mode = not DRONEKIT_AVAILABLE
        self._sim_alt  = 10.0   # metres (simulation only)

    # ------------------------------------------------------------------
    def connect(self):
        if self._sim_mode:
            log.info("SIM MODE — not connecting to real FC")
            return
        log.info(f"Connecting to FC: {self.conn_str} @ {self.baud}")
        self.vehicle = connect(
            self.conn_str, baud=self.baud,
            wait_ready=True,
            heartbeat_timeout=self.hb_timeout)
        log.info(f"Connected — firmware: {self.vehicle.version}")

    # ------------------------------------------------------------------
    def arm_and_takeoff(self, target_altitude: float):
        """Arm motors and climb to target altitude (metres)."""
        if self._sim_mode:
            log.info(f"SIM: arm_and_takeoff({target_altitude}m)")
            self._sim_alt = target_altitude
            return

        log.info("Arming...")
        self.vehicle.mode = VehicleMode("GUIDED")
        self.vehicle.armed = True
        while not self.vehicle.armed:
            time.sleep(0.5)

        log.info(f"Taking off to {target_altitude}m")
        self.vehicle.simple_takeoff(target_altitude)
        while True:
            alt = self.vehicle.location.global_relative_frame.alt
            if alt >= target_altitude * 0.95:
                log.info("Target altitude reached")
                break
            time.sleep(0.5)

    # ------------------------------------------------------------------
    def send_velocity_ned(self, vn: float, ve: float, vd: float):
        """
        Send body-frame velocity command via MAVLink SET_POSITION_TARGET.
        vn = North (forward),  ve = East (right),  vd = Down (positive=down)
        All in m/s.
        """
        if self._sim_mode:
            return

        msg = self.vehicle.message_factory.set_position_target_local_ned_encode(
            0,          # time_boot_ms
            0, 0,       # target system, component
            mavutil.mavlink.MAV_FRAME_LOCAL_NED,
            0b0000111111000111,   # type_mask: only velocity
            0, 0, 0,    # x, y, z (ignored)
            vn, ve, vd, # vx, vy, vz
            0, 0, 0,    # ax, ay, az (ignored)
            0, 0)       # yaw, yaw_rate (ignored)
        self.vehicle.send_mavlink(msg)

    # ------------------------------------------------------------------
    def send_lateral_command(self, vx_cam: float, vy_cam: float,
                              vz: float, yaw_heading: float = None):
        """
        Convenience wrapper: converts camera-frame PID output to NED.
        Camera frame: vx=right, vy=down-image → NED: vn=forward, ve=right
        """
        # For downward camera: image X = East, image Y = North (approx)
        ve = vx_cam     # East
        vn = vy_cam     # North
        vd = vz         # Down
        self.send_velocity_ned(vn, ve, vd)

    # ------------------------------------------------------------------
    def hover(self):
        """Command zero velocity — hold position."""
        log.info("HOVER command")
        self.send_velocity_ned(0.0, 0.0, 0.0)

    # ------------------------------------------------------------------
    def land(self):
        """Command LAND mode."""
        log.info("LAND command")
        if self._sim_mode:
            return
        self.vehicle.mode = VehicleMode("LAND")

    # ------------------------------------------------------------------
    def motor_shutdown(self):
        """
        Stage 9: Final motor shutdown after touchdown confirmed.
        Disarms the vehicle.
        """
        log.info("MOTOR SHUTDOWN — disarming")
        if self._sim_mode:
            return
        self.vehicle.armed = False

    # ------------------------------------------------------------------
    def get_altitude(self) -> float:
        """Returns current altitude in metres (relative)."""
        if self._sim_mode:
            return self._sim_alt
        return float(
            self.vehicle.location.global_relative_frame.alt or 0.0)

    # ------------------------------------------------------------------
    def get_heading(self) -> float:
        """Returns heading in degrees."""
        if self._sim_mode:
            return 0.0
        return float(self.vehicle.heading or 0.0)

    # ------------------------------------------------------------------
    def go_around(self, climb_m: float = 3.0):
        """Abort landing — climb back up and hover."""
        log.warning(f"GO-AROUND — climbing {climb_m}m")
        if self._sim_mode:
            return
        alt = self.get_altitude() + climb_m
        self.vehicle.simple_goto(
            LocationGlobalRelative(
                self.vehicle.location.global_relative_frame.lat,
                self.vehicle.location.global_relative_frame.lon,
                alt))

    # ------------------------------------------------------------------
    def close(self):
        if self.vehicle:
            self.vehicle.close()
            log.info("Vehicle connection closed")
