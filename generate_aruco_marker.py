"""
scripts/generate_aruco_marker.py
---------------------------------
Generates and saves the ArUco landing marker as a PDF/PNG.
Print at exactly 20cm x 20cm and place on the landing platform.

Usage:
    python3 scripts/generate_aruco_marker.py --id 42 --size 600
"""
import cv2
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))


DICT_MAP = {
    "DICT_4X4_50":  cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_50":  cv2.aruco.DICT_5X5_50,
}


def generate(marker_id: int, size_px: int, dict_name: str, out: str):
    d = cv2.aruco.getPredefinedDictionary(DICT_MAP[dict_name])
    img = cv2.aruco.generateImageMarker(d, marker_id, size_px)

    # Add white border (aids detection near edges)
    border = size_px // 8
    bordered = cv2.copyMakeBorder(
        img, border, border, border, border,
        cv2.BORDER_CONSTANT, value=255)

    cv2.imwrite(out, bordered)
    print(f"Saved: {out}")
    print(f"  Dict : {dict_name}")
    print(f"  ID   : {marker_id}")
    print(f"  Size : {size_px}px + {border}px border")
    print(f"  Print at 20x20cm for config marker_size_m: 0.20")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--id",   type=int,  default=42)
    p.add_argument("--size", type=int,  default=600,
                   help="Marker image size in pixels")
    p.add_argument("--dict", default="DICT_4X4_50",
                   choices=list(DICT_MAP.keys()))
    p.add_argument("--out",  default="aruco_marker_42.png")
    args = p.parse_args()
    generate(args.id, args.size, args.dict, args.out)
