#!/usr/bin/env python3
"""
People Counter — NiceGUI interface
-----------------------------------
Run:  python app.py
Then open http://localhost:8080 (opens automatically).

Zone drawing:
  1. Start the camera.
  2. Click "Draw Zone" — feed freezes on a still frame.
  3. Click the image to place polygon vertices.
  4. Click "✓ Confirm" in the toolbar (needs >= 3 points).
  5. Repeat any time to redraw.
"""

import asyncio
import base64
import threading
import time
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
from nicegui import events, ui

# ── Constants ─────────────────────────────────────────────────────────────────
PERSON_CLASS = 0

MODELS: dict[str, str] = {
    # name shown in UI  :  ultralytics model file
    "YOLO 11 nano  (fastest)":  "yolo11n.pt",
    "YOLO 11 small":            "yolo11s.pt",
    "YOLO 11 medium":           "yolo11m.pt",
    "YOLOv8 nano":              "yolov8n.pt",
    "YOLOv8 small":             "yolov8s.pt",
    "YOLOv8 medium":            "yolov8m.pt",
    "YOLOv9c":                  "yolov9c.pt",
    "RT-DETR large":            "rtdetr-l.pt",
}

DEFAULT_MODEL_LABEL = "YOLO 11 nano  (fastest)"


# ── Zone hit-test ─────────────────────────────────────────────────────────────
def _in_polygon(detections: sv.Detections, polygon: np.ndarray) -> np.ndarray:
    """Return a bool mask: True for each detection whose bounding-box centre
    lies inside *polygon*.

    We intentionally do NOT use sv.PolygonZone.trigger() because it clips
    bounding boxes to the polygon's own bounding rectangle before computing
    anchors.  Any box that extends beyond that rectangle (common — people's
    feet go below the drawn zone) gets its anchor clamped to the polygon edge,
    which then falls *outside* the polygon mask → count = 0 even though the
    person is clearly inside the zone.

    cv2.pointPolygonTest works directly in frame-pixel space with no clipping.
    """
    if len(detections) == 0:
        return np.zeros(0, dtype=bool)
    xyxy = detections.xyxy                              # (N, 4)  x1 y1 x2 y2
    cx   = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
    cy   = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
    poly = polygon.reshape(-1, 1, 2).astype(np.float32)
    return np.array(
        [cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0
         for x, y in zip(cx, cy)],
        dtype=bool,
    )


# ── Shared app state ───────────────────────────────────────────────────────────
class State:
    def __init__(self) -> None:
        self.cap:   Optional[cv2.VideoCapture] = None
        self.model: Optional[YOLO]             = None
        self.zone:  Optional[sv.PolygonZone]   = None

        self.polygon_points: list[tuple[int, int]] = []
        self.static_frame:   Optional[np.ndarray]  = None

        self.running    = False
        self.drawing    = False
        self.confidence = 0.4

        self.latest_raw:       Optional[np.ndarray] = None  # last raw frame (no annotation)
        self.latest_annotated: Optional[np.ndarray] = None
        self.count        = 0
        self.thread_error: Optional[str] = None
        self.lock  = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    # ── lifecycle ──────────────────────────────────────────────────────────
    def start(self, camera_index: int, model_file: str) -> None:
        """Load model + open camera + start detection thread (blocking call)."""
        if self.running:
            return
        self.model = YOLO(model_file)
        self.cap   = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_index}")
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.running = False
        if self._thread:
            self._thread.join(timeout=3)
        if self.cap:
            self.cap.release()
            self.cap = None
        with self.lock:
            self.latest_raw       = None
            self.latest_annotated = None
            self.count = 0

    # ── detection thread ───────────────────────────────────────────────────
    def _loop(self) -> None:
        """Entry point for the detection thread. Catches exceptions so the
        UI can surface them instead of the thread dying silently."""
        try:
            self._detect()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.thread_error = str(exc)
            self.running = False

    def _detect(self) -> None:
        box_ann   = sv.BoxAnnotator(color=sv.Color.GREEN, thickness=2)
        label_ann = sv.LabelAnnotator(color=sv.Color.GREEN, text_scale=0.5)
        # Cache the zone_ann so we don't recreate it every frame
        zone_ann: Optional[sv.PolygonZoneAnnotator] = None
        last_zone = None

        while self.running:
            if self.drawing or self.cap is None:
                time.sleep(0.04)
                continue

            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.04)
                continue

            # ── Cache raw frame for zone drawing (UI thread reads this) ──
            # This avoids the UI thread ever calling self.cap.read() directly,
            # which would race with this thread on the same VideoCapture object.
            with self.lock:
                self.latest_raw = frame

            results = self.model(
                frame, classes=[PERSON_CLASS],
                conf=self.confidence, verbose=False,
            )[0]
            dets = sv.Detections.from_ultralytics(results)

            annotated = frame.copy()
            count     = 0

            # Snapshot zone reference so it can't change mid-frame
            zone = self.zone

            if zone is not None:
                # Rebuild zone_ann only when the zone object changes
                if zone is not last_zone:
                    zone_ann  = sv.PolygonZoneAnnotator(
                        zone=zone, color=sv.Color.GREEN,
                        thickness=2, display_in_zone_count=False,
                    )
                    last_zone = zone

                mask    = _in_polygon(dets, zone.polygon)
                in_zone = dets[mask]
                count   = len(in_zone)

                annotated = zone_ann.annotate(scene=annotated)
                annotated = box_ann.annotate(scene=annotated, detections=in_zone)
                labels    = [f"{c:.0%}" for c in in_zone.confidence]
                annotated = label_ann.annotate(scene=annotated, detections=in_zone, labels=labels)
            else:
                zone_ann  = None
                last_zone = None
                count     = len(dets)
                annotated = box_ann.annotate(scene=annotated, detections=dets)
                labels    = [f"{c:.0%}" for c in dets.confidence]
                annotated = label_ann.annotate(scene=annotated, detections=dets, labels=labels)

            with self.lock:
                self.latest_annotated = annotated
                self.count = count

    # ── zone helpers ───────────────────────────────────────────────────────
    def grab_static_frame(self) -> Optional[np.ndarray]:
        """Switch to drawing mode.

        Uses the last raw frame cached by the detection thread — never reads
        from self.cap on the UI thread, which would race with the detection
        thread and corrupt the VideoCapture internal state.
        """
        self.drawing        = True
        self.polygon_points = []
        with self.lock:
            raw = self.latest_raw
        if raw is not None:
            self.static_frame = raw.copy()
            return self.static_frame
        return None

    def apply_zone(self) -> bool:
        if len(self.polygon_points) < 3:
            return False
        self.zone = sv.PolygonZone(
            polygon=np.array(self.polygon_points, dtype=np.int32)
        )
        self.drawing        = False
        self.polygon_points = []
        self.static_frame   = None
        return True

    def cancel_drawing(self) -> None:
        self.drawing        = False
        self.polygon_points = []
        self.static_frame   = None

    def clear_zone(self) -> None:
        self.zone = None


state = State()


# ── Image helpers ─────────────────────────────────────────────────────────────
def to_b64(frame: np.ndarray, quality: int = 80) -> str:
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def polygon_svg(points: list[tuple[int, int]]) -> str:
    """Build an SVG overlay showing the polygon being drawn."""
    if not points:
        return ""
    parts = []
    if len(points) >= 3:
        pts = " ".join(f"{x},{y}" for x, y in points)
        parts.append(
            f'<polygon points="{pts}" '
            f'fill="lime" fill-opacity="0.15" stroke="lime" stroke-width="2"/>'
        )
        # Dashed closing edge
        x0, y0 = points[0]
        xn, yn = points[-1]
        parts.append(
            f'<line x1="{xn}" y1="{yn}" x2="{x0}" y2="{y0}" '
            f'stroke="lime" stroke-width="1.5" stroke-dasharray="6 4"/>'
        )
    elif len(points) == 2:
        x0, y0 = points[0]
        x1, y1 = points[1]
        parts.append(
            f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" '
            f'stroke="lime" stroke-width="2"/>'
        )
    # Vertex dots + labels
    for i, (x, y) in enumerate(points):
        parts.append(
            f'<circle cx="{x}" cy="{y}" r="7" '
            f'fill="red" stroke="white" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{x + 10}" y="{y - 8}" '
            f'fill="white" font-size="14" font-weight="bold" '
            f'stroke="black" stroke-width="0.4">{i + 1}</text>'
        )
    return "\n".join(parts)


# ── UI page ───────────────────────────────────────────────────────────────────
@ui.page("/")
def index() -> None:
    ui.page_title("People Counter")

    # ── mouse handler ──────────────────────────────────────────────────────
    def on_image_click(e: events.MouseEventArguments) -> None:
        if not state.drawing:
            return
        state.polygon_points.append((int(e.image_x), int(e.image_y)))
        n = len(state.polygon_points)
        img_el.set_content(polygon_svg(state.polygon_points))
        pts_badge.set_text(f"{n} pt{'s' if n != 1 else ''}")
        confirm_btn.enable() if n >= 3 else confirm_btn.disable()

    # ── callbacks ──────────────────────────────────────────────────────────
    async def toggle_camera() -> None:
        if not state.running:
            cam   = int(camera_input.value or 0)
            label = str(model_select.value)
            mfile = MODELS[label]
            start_btn.disable()
            status_lbl.set_text("Loading model…")
            try:
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, lambda: state.start(cam, mfile))
                start_btn.set_text("⏹ Stop Camera")
                start_btn.props("color=negative")
                draw_btn.enable()
                clear_btn.enable()
                status_lbl.set_text("Running")
            except RuntimeError as exc:
                ui.notify(str(exc), color="negative")
                status_lbl.set_text(f"Error: {exc}")
            finally:
                start_btn.enable()
        else:
            state.stop()
            start_btn.set_text("▶ Start Camera")
            start_btn.props("color=primary")
            draw_btn.disable()
            clear_btn.disable()
            _leave_drawing_mode()
            img_el.set_source("")
            img_el.set_content("")
            count_lbl.set_text("—")
            status_lbl.set_text("Stopped")

    def on_draw_zone() -> None:
        frame = state.grab_static_frame()
        if frame is None:
            ui.notify("Could not grab a frame from the camera", color="negative")
            state.drawing = False
            return
        img_el.set_source(to_b64(frame))
        img_el.set_content("")
        _enter_drawing_mode()

    def on_confirm_zone() -> None:
        ok = state.apply_zone()
        if not ok:
            ui.notify("Place at least 3 points first", color="warning")
            return
        img_el.set_content("")
        _leave_drawing_mode()
        status_lbl.set_text("Running — zone active ✓")
        ui.notify("Zone saved!", color="positive")

    def on_cancel_drawing() -> None:
        state.cancel_drawing()
        img_el.set_content("")
        _leave_drawing_mode()
        status_lbl.set_text("Running")

    def on_undo() -> None:
        if state.polygon_points:
            state.polygon_points.pop()
        n = len(state.polygon_points)
        img_el.set_content(polygon_svg(state.polygon_points))
        pts_badge.set_text(f"{n} pt{'s' if n != 1 else ''}")
        confirm_btn.enable() if n >= 3 else confirm_btn.disable()

    def on_clear_zone() -> None:
        state.clear_zone()
        status_lbl.set_text("Running — no zone (whole frame)")

    def on_confidence_change(e: events.ValueChangeEventArguments) -> None:
        v = float(e.value)
        state.confidence = v
        conf_lbl.set_text(f"{v:.0%}")

    # Drawing mode helpers (show/hide the toolbar + badge)
    def _enter_drawing_mode() -> None:
        drawing_toolbar.set_visibility(True)
        pts_badge.set_text("0 pts")
        confirm_btn.disable()
        draw_btn.disable()
        status_lbl.set_text("Drawing — click the image to add points")

    def _leave_drawing_mode() -> None:
        drawing_toolbar.set_visibility(False)
        draw_btn.enable() if state.running else draw_btn.disable()

    # ── layout ─────────────────────────────────────────────────────────────
    with ui.row().classes("w-full min-h-screen gap-0 bg-gray-100"):

        # ── Sidebar ────────────────────────────────────────────────────────
        with ui.card().classes(
            "w-72 min-h-screen rounded-none shadow-xl flex flex-col gap-3 p-5 bg-white shrink-0"
        ):
            ui.label("People Counter").classes("text-2xl font-extrabold tracking-tight")

            # Supervision badge
            with ui.row().classes("gap-1 items-center"):
                ui.badge("supervision", color="blue").classes("text-xs")
                ui.badge("YOLO", color="green").classes("text-xs")
                ui.label("powered").classes("text-xs text-gray-400")

            ui.separator()

            # Count display
            ui.label("IN ZONE").classes(
                "text-xs font-semibold text-gray-400 tracking-widest uppercase"
            )
            count_lbl = ui.label("—").classes(
                "text-8xl font-black text-green-500 leading-none text-center w-full"
            )

            ui.separator()

            # Settings
            ui.label("Settings").classes(
                "text-sm font-semibold text-gray-500 uppercase tracking-wide"
            )
            camera_input = ui.number(
                "Camera index", value=0, min=0, max=10, step=1
            ).classes("w-full")

            ui.label("Detection model").classes("text-xs text-gray-500 mt-1")
            model_select = ui.select(
                list(MODELS.keys()),
                label="Model",
                value=DEFAULT_MODEL_LABEL,
            ).classes("w-full")

            ui.tooltip(
                "YOLO detects people. Supervision handles zone drawing & counting."
            ).classes("text-xs")

            with ui.row().classes("w-full items-center justify-between mt-1"):
                ui.label("Confidence").classes("text-sm text-gray-500")
                conf_lbl = ui.label("40%").classes(
                    "text-sm font-semibold text-gray-700"
                )
            ui.slider(
                min=0.1, max=0.9, step=0.05, value=0.4,
                on_change=on_confidence_change,
            ).classes("w-full")

            ui.separator()

            # Camera control
            ui.label("Camera").classes(
                "text-sm font-semibold text-gray-500 uppercase tracking-wide"
            )
            start_btn = ui.button(
                "▶ Start Camera", on_click=toggle_camera
            ).classes("w-full")

            ui.separator()

            # Zone controls
            ui.label("Zone").classes(
                "text-sm font-semibold text-gray-500 uppercase tracking-wide"
            )
            draw_btn = ui.button(
                "✏ Draw Zone", on_click=on_draw_zone, color="secondary"
            ).classes("w-full")
            clear_btn = ui.button(
                "✕ Clear Zone", on_click=on_clear_zone, color="secondary"
            ).classes("w-full")
            draw_btn.disable()
            clear_btn.disable()

            ui.separator()

            with ui.column().classes("gap-1"):
                ui.label("What is Supervision?").classes("text-xs font-semibold text-gray-500")
                ui.label(
                    "Supervision is an open-source library by Roboflow that "
                    "handles polygon zones, bounding box drawing, and people "
                    "counting. It is always active — you don't choose it "
                    "separately from the model."
                ).classes("text-xs text-gray-400 leading-snug")

            ui.separator()
            status_lbl = ui.label("Idle").classes("text-xs italic text-gray-400")

        # ── Main area ──────────────────────────────────────────────────────
        with ui.column().classes("flex-1 p-6 gap-3"):

            # ── Drawing toolbar (hidden until drawing mode) ─────────────────
            # Placed ABOVE the image so it's always visible without scrolling
            with ui.card().classes(
                "w-full p-3 bg-yellow-50 border border-yellow-300 rounded-xl"
            ) as drawing_toolbar:
                with ui.row().classes("w-full items-center gap-3 flex-wrap"):
                    ui.icon("edit", color="orange").classes("text-xl shrink-0")
                    ui.label("Click the image to place zone vertices").classes(
                        "text-sm text-gray-700 flex-1"
                    )
                    pts_badge = ui.badge("0 pts", color="orange").classes("text-sm px-2 py-1")
                    ui.button(
                        "↩ Undo", on_click=on_undo
                    ).props("outline color=warning size=sm")
                    confirm_btn = ui.button(
                        "✓ Confirm Zone", on_click=on_confirm_zone
                    ).props("color=positive size=sm")
                    ui.button(
                        "✕ Cancel", on_click=on_cancel_drawing
                    ).props("outline color=negative size=sm")
            drawing_toolbar.set_visibility(False)

            # ── Camera feed ────────────────────────────────────────────────
            img_el = ui.interactive_image(
                source="",
                on_mouse=on_image_click,
                events=["click"],
                cross=False,
                sanitize=False,   # avoid async DOMPurify race that drops first set_content()
            ).classes("w-full rounded-xl shadow-lg")

    # ── Live-update timer ──────────────────────────────────────────────────
    def refresh() -> None:
        # Surface any exception from the detection thread
        if state.thread_error:
            err = state.thread_error
            state.thread_error = None
            ui.notify(f"Detection error: {err}", color="negative", timeout=0)
            status_lbl.set_text(f"Error: {err}")
            start_btn.set_text("▶ Start Camera")
            start_btn.props("color=primary")
            start_btn.enable()
            draw_btn.disable()
            clear_btn.disable()
            return

        if not state.running or state.drawing:
            return
        with state.lock:
            frame = state.latest_annotated
            count = state.count
        if frame is not None:
            img_el.set_source(to_b64(frame))
        count_lbl.set_text(str(count))

    ui.timer(0.05, refresh)


# ── Entry point ───────────────────────────────────────────────────────────────
ui.run(title="People Counter", port=8080, reload=False, show=True)
