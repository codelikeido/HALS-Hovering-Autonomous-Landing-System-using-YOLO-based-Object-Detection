"""
tests/test_gpio.py
-------------------
Verifies the contact sensor wiring on the Raspberry Pi.
Run BEFORE the main mission to confirm the limit switch works.

Wiring:
    One leg of switch → BCM pin 17  (physical pin 11)
    Other leg         → GND         (physical pin 9)

Usage:
    python3 tests/test_gpio.py
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config_loader import load_config
from utils.logger import get_logger

log = get_logger("TestGPIO")


def test():
    cfg = load_config()
    pin = cfg["touchdown"]["contact_gpio_pin"]

    try:
        import RPi.GPIO as GPIO
    except ImportError:
        log.error("RPi.GPIO not installed. Run: pip install RPi.GPIO")
        return

    GPIO.setmode(GPIO.BCM)
    GPIO.setup(pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)

    log.info(f"Monitoring BCM pin {pin} (physical pin 11)")
    log.info("Press the limit switch — you should see TRIGGERED below.")
    log.info("Press Ctrl+C to stop.\n")

    prev = None
    try:
        while True:
            val = GPIO.input(pin)
            if val != prev:
                if val == GPIO.LOW:
                    log.info(">>> TRIGGERED (switch closed) <<<")
                else:
                    log.info("    Released (switch open)")
                prev = val
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        GPIO.cleanup()
        log.info("GPIO cleaned up.")


if __name__ == "__main__":
    test()
