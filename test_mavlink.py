"""
tests/test_mavlink.py
----------------------
Tests MAVLink connection to Pixhawk and basic commands.
Run this BEFORE main.py to verify FC communication.

Usage:
    python3 tests/test_mavlink.py
    python3 tests/test_mavlink.py --sim   (uses SITL UDP)
"""
import sys
import time
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config_loader import load_config
from utils.logger import get_logger
from core.flight_controller import FlightController

log = get_logger("TestMAVLink")


def test(sim: bool):
    cfg = load_config()
    if sim:
        cfg["mavlink"]["connection_string"] = "udp:127.0.0.1:14550"
        log.info("SIM mode — using SITL UDP")

    fc = FlightController(cfg)

    print("\n[1] Connecting...")
    fc.connect()
    print("    OK")

    if not fc._sim_mode:
        v = fc.vehicle
        print(f"[2] Firmware     : {v.version}")
        print(f"    Mode         : {v.mode.name}")
        print(f"    Armed        : {v.armed}")
        print(f"    Altitude     : {fc.get_altitude():.1f}m")
        print(f"    Heading      : {fc.get_heading():.0f}°")
        print(f"    GPS fix      : {v.gps_0.fix_type}")
        print(f"    Battery      : {v.battery.voltage:.2f}V")

    print("[3] Sending hover command (zero velocity)...")
    fc.hover()
    print("    OK")

    print("[4] All tests passed.")
    fc.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sim", action="store_true")
    args = p.parse_args()
    test(args.sim)
