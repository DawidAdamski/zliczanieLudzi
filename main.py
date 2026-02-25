#!/usr/bin/env python3
"""
People Counter with Polygon Zone
---------------------------------
Draw a zone on the live camera frame, then count how many people are inside it.

Controls
--------
  Setup screen:
    Left click       - Add a polygon point
    Right click      - Finish polygon (needs >= 3 points)
    Enter            - Finish polygon (needs >= 3 points)
    R                - Reset / clear all points
    Escape           - Quit without saving the zone

  Counting screen:
    R                - Redraw the zone
    Q / Escape       - Quit
"""

import sys
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv

# ── Configuration ─────────────────────────────────────────────────────────────
CAMERA_INDEX = 0          # 0 = default webcam; change if you have multiple cameras
MODEL_PATH   = "yolov8n.pt"  # auto-downloaded on first run (~6 MB)
PERSON_CLASS = 0          # COCO class index for "person"
CONFIDENCE   = 0.4        # minimum detection confidence

# Window titles
WIN_SETUP    = "Setup Zone"
WIN_COUNT    = "People Counter"
# ──────────────────────────────────────────────────────────────────────────────


class ZoneDrawer:
    """
    Lets the user click polygon vertices on a still frame.
    Returns the numpy array of points, or None if cancelled.
    """

    def __init__(self, frame: np.ndarray) -> None:
        self.original  = frame.copy()
        self.points: list[list[int]] = []
        self.mouse_pos = (0, 0)
        self.done      = False

    # ── mouse callback ──────────────────────────────────────────────────────
    def _on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        self.mouse_pos = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append([x, y])
        elif event == cv2.EVENT_RBUTTONDOWN:
            if len(self.points) >= 3:
                self.done = True

    # ── drawing ─────────────────────────────────────────────────────────────
    def _render(self) -> np.ndarray:
        frame = self.original.copy()

        if len(self.points) >= 3:
            pts     = np.array(self.points, dtype=np.int32)
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], (0, 220, 0))
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 220, 0), thickness=2)
        elif len(self.points) == 2:
            cv2.line(frame, tuple(self.points[0]), tuple(self.points[1]),
                     (0, 220, 0), 2)

        # Points
        for pt in self.points:
            cv2.circle(frame, tuple(pt), 6, (0, 0, 220), -1)
            cv2.circle(frame, tuple(pt), 6, (255, 255, 255), 1)

        # Ghost line from last point to cursor
        if self.points:
            cv2.line(frame, tuple(self.points[-1]), self.mouse_pos,
                     (180, 180, 180), 1, cv2.LINE_AA)

        # HUD
        h = frame.shape[0]
        lines = [
            f"Points placed: {len(self.points)}",
            "R: reset",
            "Enter / Right-click: confirm (>= 3 pts)",
            "Left-click: add point",
        ]
        for i, text in enumerate(lines):
            y = h - 15 - i * 24
            cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return frame

    # ── public entry point ──────────────────────────────────────────────────
    def run(self) -> Optional[np.ndarray]:
        cv2.namedWindow(WIN_SETUP, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WIN_SETUP, self._on_mouse)

        while not self.done:
            cv2.imshow(WIN_SETUP, self._render())
            key = cv2.waitKey(16) & 0xFF

            if key == ord('r'):
                self.points = []
            elif key in (13, 10):          # Enter
                if len(self.points) >= 3:
                    self.done = True
            elif key == 27:                # Escape — cancel
                cv2.destroyWindow(WIN_SETUP)
                return None

        cv2.destroyWindow(WIN_SETUP)
        return np.array(self.points, dtype=np.int32) if len(self.points) >= 3 else None


# ── Helpers ───────────────────────────────────────────────────────────────────

def read_frame(cap: cv2.VideoCapture, attempts: int = 5) -> Optional[np.ndarray]:
    """Try to grab a valid frame, discarding initial dark/empty frames."""
    for _ in range(attempts):
        ret, frame = cap.read()
        if ret and frame is not None:
            return frame
    return None


def build_annotators(zone: sv.PolygonZone):
    """Create (or recreate) all supervision annotators for a given zone."""
    zone_ann  = sv.PolygonZoneAnnotator(zone=zone, color=sv.Color.GREEN, thickness=2)
    box_ann   = sv.BoxAnnotator(color=sv.Color.GREEN, thickness=2)
    label_ann = sv.LabelAnnotator(color=sv.Color.GREEN, text_scale=0.5)
    return zone_ann, box_ann, label_ann


def draw_count(frame: np.ndarray, count: int) -> None:
    """Overlay the in-zone people count on the frame (in-place)."""
    text = f"People in zone: {count}"
    cv2.putText(frame, text, (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(frame, text, (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 220, 0), 3, cv2.LINE_AA)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    # Load model (downloads automatically on first run)
    print("Loading model…")
    model = YOLO(MODEL_PATH)

    # Open camera
    print(f"Opening camera {CAMERA_INDEX}…")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        sys.exit(f"ERROR: Cannot open camera {CAMERA_INDEX}.")

    # Grab a reference frame for zone drawing
    frame = read_frame(cap)
    if frame is None:
        cap.release()
        sys.exit("ERROR: Cannot read from camera.")

    # ── Zone setup ──────────────────────────────────────────────────────────
    print("Draw your counting zone on the window that just opened.")
    polygon = ZoneDrawer(frame).run()

    if polygon is None:
        cap.release()
        cv2.destroyAllWindows()
        sys.exit("No zone defined — exiting.")

    zone                       = sv.PolygonZone(polygon=polygon)
    zone_ann, box_ann, lbl_ann = build_annotators(zone)

    # ── Counting loop ───────────────────────────────────────────────────────
    print("Counting started.  Q / Escape = quit   R = redraw zone")
    cv2.namedWindow(WIN_COUNT, cv2.WINDOW_NORMAL)

    while True:
        frame = read_frame(cap, attempts=1)
        if frame is None:
            print("WARNING: Lost camera feed.")
            break

        # Detect people
        results    = model(frame, classes=[PERSON_CLASS],
                           conf=CONFIDENCE, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)

        # Keep only detections inside the zone
        in_zone_mask = zone.trigger(detections=detections)
        in_zone      = detections[in_zone_mask]

        # Build labels
        labels = [f"{conf:.0%}" for conf in in_zone.confidence]

        # Annotate
        annotated = frame.copy()
        annotated = zone_ann.annotate(scene=annotated)
        annotated = box_ann.annotate(scene=annotated, detections=in_zone)
        annotated = lbl_ann.annotate(scene=annotated, detections=in_zone,
                                     labels=labels)
        draw_count(annotated, len(in_zone))

        cv2.imshow(WIN_COUNT, annotated)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):          # Q or Escape
            break
        elif key == ord('r'):              # Redraw zone
            fresh = read_frame(cap)
            if fresh is not None:
                new_polygon = ZoneDrawer(fresh).run()
                if new_polygon is not None:
                    polygon                    = new_polygon
                    zone                       = sv.PolygonZone(polygon=polygon)
                    zone_ann, box_ann, lbl_ann = build_annotators(zone)
            cv2.namedWindow(WIN_COUNT, cv2.WINDOW_NORMAL)  # restore window

    cap.release()
    cv2.destroyAllWindows()
    print("Bye.")


if __name__ == "__main__":
    main()
