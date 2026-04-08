"""
core/detector.py  —  Stage 2: Platform & ArUco detection
---------------------------------------------------------
Stage 2a: YOLO via cv2.dnn (coarse bounding box of moving platform)
Stage 2b: ArUco marker for precise 6-DOF pose estimation
"""
import cv2
import numpy as np
from pathlib import Path
from utils.config_loader import get_camera_matrix, get_dist_coeffs
from utils.logger import get_logger

log = get_logger("Detector")

# ArUco dict name → OpenCV constant
ARUCO_DICTS = {
    "DICT_4X4_50":   cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100":  cv2.aruco.DICT_4X4_100,
    "DICT_5X5_50":   cv2.aruco.DICT_5X5_50,
    "DICT_6X6_250":  cv2.aruco.DICT_6X6_250,
}


class DetectionResult:
    """Container for one detection frame."""
    def __init__(self):
        self.aruco_found    = False
        self.aruco_corners  = None          # (1,4,2) float32
        self.aruco_centroid = None          # (cx, cy) in pixels
        self.aruco_area_px  = 0.0           # bounding box area
        self.rvec           = None          # rotation vector  (3,1)
        self.tvec           = None          # translation vec  (3,1)
        self.yolo_found     = False
        self.yolo_bbox      = None          # (x1,y1,x2,y2)
        self.yolo_centroid  = None
        self.confidence     = 0.0


class PlatformDetector:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        ac = cfg["aruco"]
        self.marker_id   = ac["marker_id"]
        self.marker_size = ac["marker_size_m"]
        self.K = get_camera_matrix(cfg)
        self.D = get_dist_coeffs(cfg)

        # ---- ArUco setup ----
        dict_name = ac.get("dictionary", "DICT_4X4_50")
        aruco_dict_id = ARUCO_DICTS.get(dict_name, cv2.aruco.DICT_4X4_50)
        self.aruco_dict   = cv2.aruco.getPredefinedDictionary(aruco_dict_id)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.aruco_detector = cv2.aruco.ArucoDetector(
            self.aruco_dict, self.aruco_params)

        # 3-D marker corners in marker frame (metres)
        s = self.marker_size / 2.0
        self.obj_pts = np.array([
            [-s,  s, 0], [ s,  s, 0],
            [ s, -s, 0], [-s, -s, 0]
        ], dtype=np.float32)

        # ---- YOLO setup (optional — needs model files) ----
        self.yolo_ready = False
        yolo_cfg    = Path("config/yolo/yolo.cfg")
        yolo_weights = Path("config/yolo/yolo.weights")
        yolo_names  = Path("config/yolo/obj.names")
        if yolo_cfg.exists() and yolo_weights.exists():
            self.net = cv2.dnn.readNet(
                str(yolo_weights), str(yolo_cfg))
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            with open(yolo_names) as f:
                self.class_names = [l.strip() for l in f.readlines()]
            layer_names = self.net.getLayerNames()
            self.out_layers = [
                layer_names[i - 1]
                for i in self.net.getUnconnectedOutLayers().flatten()]
            self.yolo_ready = True
            log.info("YOLO model loaded")
        else:
            log.warning("YOLO model files not found — running ArUco-only mode")

    # ------------------------------------------------------------------
    def detect(self, frame_bgr: np.ndarray, frame_gray: np.ndarray
               ) -> DetectionResult:
        result = DetectionResult()
        self._detect_aruco(frame_gray, result)
        if self.yolo_ready:
            self._detect_yolo(frame_bgr, result)
        # Merge confidence
        if result.aruco_found:
            result.confidence = 1.0
        elif result.yolo_found:
            result.confidence = 0.7
        return result

    # ------------------------------------------------------------------
    def _detect_aruco(self, gray: np.ndarray, result: DetectionResult):
        corners, ids, _ = self.aruco_detector.detectMarkers(gray)
        if ids is None:
            return
        for i, mid in enumerate(ids.flatten()):
            if mid != self.marker_id:
                continue
            c = corners[i][0]                       # (4,2)
            cx = float(np.mean(c[:, 0]))
            cy = float(np.mean(c[:, 1]))

            # Pose estimation
            ok, rvec, tvec = cv2.solvePnP(
                self.obj_pts, c, self.K, self.D,
                flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue

            # Area (proxy for altitude)
            area = float(cv2.contourArea(c.astype(np.float32)))

            result.aruco_found    = True
            result.aruco_corners  = c
            result.aruco_centroid = (cx, cy)
            result.aruco_area_px  = area
            result.rvec           = rvec
            result.tvec           = tvec
            return

    # ------------------------------------------------------------------
    def _detect_yolo(self, frame: np.ndarray, result: DetectionResult):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame, 1/255.0, (416, 416), swapRB=True, crop=False)
        self.net.setInput(blob)
        outputs = self.net.forward(self.out_layers)

        best_conf = 0.0
        best_box  = None
        for out in outputs:
            for det in out:
                scores = det[5:]
                cls    = int(np.argmax(scores))
                conf   = float(scores[cls])
                if conf < 0.5:
                    continue
                cx = int(det[0] * w)
                cy = int(det[1] * h)
                bw = int(det[2] * w)
                bh = int(det[3] * h)
                x1 = max(0, cx - bw // 2)
                y1 = max(0, cy - bh // 2)
                x2 = min(w, cx + bw // 2)
                y2 = min(h, cy + bh // 2)
                if conf > best_conf:
                    best_conf = conf
                    best_box  = (x1, y1, x2, y2)

        if best_box:
            x1, y1, x2, y2 = best_box
            result.yolo_found    = True
            result.yolo_bbox     = best_box
            result.yolo_centroid = ((x1+x2)//2, (y1+y2)//2)
            if not result.aruco_found:
                result.confidence = best_conf

    # ------------------------------------------------------------------
    def draw(self, frame: np.ndarray, result: DetectionResult
             ) -> np.ndarray:
        vis = frame.copy()
        if result.aruco_found:
            cv2.aruco.drawDetectedMarkers(vis, [result.aruco_corners[np.newaxis]])
            cv2.drawFrameAxes(vis, self.K, self.D,
                              result.rvec, result.tvec, 0.1)
            cx, cy = int(result.aruco_centroid[0]), int(result.aruco_centroid[1])
            cv2.circle(vis, (cx, cy), 6, (0, 255, 0), -1)
        if result.yolo_found:
            x1, y1, x2, y2 = result.yolo_bbox
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 165, 0), 2)
        return vis
