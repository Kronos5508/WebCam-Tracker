#!/usr/bin/env python3
"""Local webcam preview with two-hand zoom and peace-triggered invisibility."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

try:
    import cv2
    import mediapipe as mp
    import numpy as np

except ImportError as exc:
    missing = getattr(exc, "name", "a required package")
    print(
        f"Missing dependency: {missing}. Install dependencies with: "
        "python -m pip install -r requirements.txt",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc

MIN_ZOOM_SCALE = 0.5
MAX_ZOOM_SCALE = 2.5
PARTICLE_TRANSITION_SECONDS = 3.25
INVISIBILITY_MASK_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
FACE_INNER_MOUTH_POLYGON = (
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
)


def _unique_face_edges(connections):
    edges = {tuple(sorted(edge)) for edge in connections}
    return np.asarray(sorted(edges), dtype=np.int32).reshape(-1, 2)


FACE_MAP_CONNECTIONS = (
    (
        _unique_face_edges(mp.solutions.face_mesh.FACEMESH_TESSELATION),
        (70, 135, 105), 1, cv2.LINE_8,
    ),
    (
        _unique_face_edges(mp.solutions.face_mesh.FACEMESH_FACE_OVAL),
        (220, 210, 120), 2, cv2.LINE_AA,
    ),
    (
        _unique_face_edges(
            mp.solutions.face_mesh.FACEMESH_LEFT_EYE
            | mp.solutions.face_mesh.FACEMESH_RIGHT_EYE
            | mp.solutions.face_mesh.FACEMESH_LEFT_IRIS
            | mp.solutions.face_mesh.FACEMESH_RIGHT_IRIS
        ),
        (255, 210, 70), 2, cv2.LINE_AA,
    ),
    (
        _unique_face_edges(
            mp.solutions.face_mesh.FACEMESH_LEFT_EYEBROW
            | mp.solutions.face_mesh.FACEMESH_RIGHT_EYEBROW
        ),
        (50, 190, 255), 2, cv2.LINE_AA,
    ),
    (
        _unique_face_edges(mp.solutions.face_mesh.FACEMESH_LIPS),
        (180, 90, 255), 2, cv2.LINE_AA,
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local webcam preview with hand zoom and peace-triggered invisibility."
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="camera device index (default: 0; try 1 for another camera)",
    )
    parser.add_argument("--width", type=int, default=1280, help="requested camera width")
    parser.add_argument("--height", type=int, default=720, help="requested camera height")
    parser.add_argument(
        "--background-delay", type=float, default=5.0,
        help="seconds to step out of view before the clean background is captured (default: 5)",
    )
    return parser.parse_args()


def read_camera_frame(camera: cv2.VideoCapture, attempts: int = 8):
    """Try briefly for a frame; some Windows camera drivers need warm-up time."""
    for attempt in range(attempts):
        ok, frame = camera.read()
        if ok and frame is not None:
            return frame
        if attempt + 1 < attempts:
            time.sleep(0.1)
    return None


def open_camera(camera_index: int, width: int, height: int):
    """Try common camera backends and return only after receiving a real frame."""
    if os.name == "nt":
        backends = [
            ("DirectShow", cv2.CAP_DSHOW),
            ("Media Foundation", cv2.CAP_MSMF),
            ("OpenCV automatic", cv2.CAP_ANY),
        ]
    else:
        backends = [("OpenCV default", cv2.CAP_ANY)]

    failures = []
    for backend_name, backend_id in backends:
        camera = cv2.VideoCapture(camera_index, backend_id)
        if not camera.isOpened():
            failures.append(f"{backend_name}: could not open")
            camera.release()
            continue

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        first_frame = read_camera_frame(camera)
        if first_frame is not None:
            print(f"Using camera {camera_index} with {backend_name}.")
            return camera, first_frame, failures

        failures.append(f"{backend_name}: opened but returned no frames")
        camera.release()

    return None, None, failures


def expand_person_mask(person_mask):
    """Expand confident segmentation edges to cover a narrow fringe."""
    person_mask = np.asarray(person_mask, dtype=np.float32)
    confident_person = (person_mask > 0.25).astype(np.uint8)
    expanded_person = cv2.dilate(
        confident_person, INVISIBILITY_MASK_KERNEL, iterations=1
    ).astype(np.float32)
    return np.maximum(person_mask, expanded_person * 0.75)


def composite_invisible(live_frame, background_plate, person_mask, expand_mask=True):
    """Replace the segmented person with the captured background plate."""
    height, width = live_frame.shape[:2]
    if background_plate.shape[:2] != (height, width):
        background_plate = cv2.resize(background_plate, (width, height))
    if person_mask.shape[:2] != (height, width):
        person_mask = cv2.resize(person_mask, (width, height))

    person_mask = person_mask.astype(np.float32)
    if expand_mask:
        person_mask = expand_person_mask(person_mask)
    alpha = np.clip((person_mask - 0.25) / 0.5, 0.0, 1.0)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.2)[:, :, None]
    blended = live_frame.astype(np.float32) * (1.0 - alpha)
    blended += background_plate.astype(np.float32) * alpha
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def measure_face_features(face_landmarks, frame):
    """Measure face-relative cues; tongue visibility is only a color heuristic."""
    points = getattr(face_landmarks, "landmark", face_landmarks)
    if points is None or len(points) <= max(FACE_INNER_MOUTH_POLYGON):
        return None

    height, width = frame.shape[:2]

    def distance(first, second):
        return math.hypot(
            (points[first].x - points[second].x) * width,
            (points[first].y - points[second].y) * height,
        )

    def mean_y(indices):
        return sum(points[index].y for index in indices) / len(indices) * height

    left_eye_width = max(distance(33, 133), 1.0)
    right_eye_width = max(distance(362, 263), 1.0)
    left_eye_open = (
        distance(159, 145) + distance(158, 153)
    ) / (2.0 * left_eye_width)
    right_eye_open = (
        distance(386, 374) + distance(385, 380)
    ) / (2.0 * right_eye_width)

    left_brow_y = mean_y((70, 63, 105, 66, 107))
    right_brow_y = mean_y((300, 293, 334, 296, 336))
    left_lid_y = mean_y((159, 158, 160))
    right_lid_y = mean_y((386, 385, 387))
    brow_lift_left = max(0.0, (left_lid_y - left_brow_y) / left_eye_width)
    brow_lift_right = max(0.0, (right_lid_y - right_brow_y) / right_eye_width)

    mouth_width = max(distance(61, 291), 1.0)
    mouth_open = distance(13, 14) / mouth_width
    mouth_center_y = (points[13].y + points[14].y) * height / 2.0
    mouth_corner_y = (points[61].y + points[291].y) * height / 2.0
    smile_cue = (mouth_center_y - mouth_corner_y) / mouth_width
    average_eye_open = (left_eye_open + right_eye_open) / 2.0

    if mouth_open >= 0.27:
        expression = "MOUTH OPEN"
    elif average_eye_open < 0.10:
        expression = "EYES CLOSED"
    elif smile_cue >= 0.035:
        expression = "SMILE"
    elif smile_cue <= -0.06:
        expression = "FROWN"
    else:
        expression = "NEUTRAL"

    mouth_polygon = np.asarray(
        [
            [
                int(round(points[index].x * width)),
                int(round(points[index].y * height)),
            ]
            for index in FACE_INNER_MOUTH_POLYGON
        ],
        dtype=np.int32,
    )
    tongue_visible = False
    tongue_outline = None
    if mouth_open >= 0.12 and frame.ndim == 3 and frame.shape[2] >= 3:
        mouth_center_x = (points[61].x + points[291].x) * width / 2.0
        lower_lip_y = mean_y((14, 17, 87, 178, 317, 402, 318))
        chin_y = points[152].y * height
        mouth_width_pixels = max(mouth_width, 1.0)
        extension_depth = min(
            mouth_width_pixels * 0.75,
            max(mouth_width_pixels * 0.45, (chin_y - lower_lip_y) * 0.65),
        )
        extension_top = lower_lip_y + mouth_width_pixels * 0.06
        extension_bottom = extension_top + extension_depth
        half_width_top = mouth_width_pixels * 0.34
        half_width_bottom = mouth_width_pixels * 0.22
        protrusion_polygon = np.asarray(
            [
                [mouth_center_x - half_width_top, extension_top],
                [mouth_center_x + half_width_top, extension_top],
                [mouth_center_x + half_width_bottom, extension_bottom],
                [mouth_center_x - half_width_bottom, extension_bottom],
            ],
            dtype=np.int32,
        )
        roi_points = np.vstack((mouth_polygon, protrusion_polygon))
        left = max(0, int(roi_points[:, 0].min()))
        top = max(0, int(roi_points[:, 1].min()))
        right = min(width, int(roi_points[:, 0].max()) + 1)
        bottom = min(height, int(roi_points[:, 1].max()) + 1)
        if right > left and bottom > top:
            offset = np.array([left, top], dtype=np.int32)
            local_mouth_polygon = mouth_polygon - offset
            local_protrusion_polygon = protrusion_polygon - offset
            crop_size = (bottom - top, right - left)
            mouth_mask = np.zeros(crop_size, dtype=np.uint8)
            protrusion_mask = np.zeros(crop_size, dtype=np.uint8)
            cv2.fillPoly(mouth_mask, [local_mouth_polygon], 255)
            cv2.fillPoly(protrusion_mask, [local_protrusion_polygon], 255)
            mouth_area = cv2.countNonZero(mouth_mask)
            protrusion_area = cv2.countNonZero(protrusion_mask)
        else:
            mouth_area = 0
            protrusion_area = 0
        if mouth_area:
            hsv = cv2.cvtColor(frame[top:bottom, left:right, :3], cv2.COLOR_BGR2HSV)
            red_low = cv2.inRange(hsv, np.array([0, 45, 45]), np.array([14, 255, 255]))
            red_high = cv2.inRange(hsv, np.array([165, 45, 45]), np.array([180, 255, 255]))
            warm_tissue = cv2.bitwise_or(red_low, red_high)
            mouth_color = cv2.bitwise_and(warm_tissue, mouth_mask)
            protrusion_color = cv2.bitwise_and(warm_tissue, protrusion_mask)
            inside_mouth_count = cv2.countNonZero(mouth_color)
            protrusion_count = cv2.countNonZero(protrusion_color)
            protrusion_threshold = max(8, int(protrusion_area * 0.12))
            tongue_visible = (
                inside_mouth_count >= max(12, int(mouth_area * 0.10))
                or protrusion_count >= protrusion_threshold
            )
            if protrusion_count >= protrusion_threshold:
                contours, _ = cv2.findContours(
                    protrusion_color, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if contours:
                    tongue_outline = max(contours, key=cv2.contourArea) + offset

    return {
        "left_eye_open": float(left_eye_open),
        "right_eye_open": float(right_eye_open),
        "brow_lift_left": float(brow_lift_left),
        "brow_lift_right": float(brow_lift_right),
        "mouth_open": float(mouth_open),
        "smile_cue": float(smile_cue),
        "expression": expression,
        "tongue_visible": bool(tongue_visible),
        "tongue_outline": tongue_outline,
    }


class FaceMotionState:
    """Report smoothed frame-to-frame changes in normalized brow separation."""

    def __init__(self, smoothing: float = 0.35):
        self.smoothing = max(0.0, min(1.0, smoothing))
        self.previous_lift = None
        self.smoothed_delta = 0.0

    def update(self, features):
        if not features:
            self.previous_lift = None
            self.smoothed_delta = 0.0
            return "NO FACE"

        current_lift = (
            features["brow_lift_left"] + features["brow_lift_right"]
        ) / 2.0
        if self.previous_lift is not None:
            delta = current_lift - self.previous_lift
            self.smoothed_delta = (
                (1.0 - self.smoothing) * self.smoothed_delta
                + self.smoothing * delta
            )
        self.previous_lift = current_lift

        if self.smoothed_delta > 0.006:
            return "RISING"
        if self.smoothed_delta < -0.006:
            return "LOWERING"
        return "STEADY"


def draw_face_map(frame, face_landmarks):
    """Draw a deduplicated thin mesh and stronger outlines around key features."""
    height, width = frame.shape[:2]
    points = getattr(face_landmarks, "landmark", face_landmarks)
    coordinates = np.asarray(
        [
            [int(round(point.x * width)), int(round(point.y * height))]
            for point in points
        ],
        dtype=np.int32,
    )
    for edges, color, thickness, line_type in FACE_MAP_CONNECTIONS:
        cv2.polylines(
            frame, coordinates[edges], False, color, thickness, line_type
        )


def draw_tongue_outline(frame, face_features):
    """Highlight a color-detected tongue protrusion; this is not a mesh."""
    if face_features and face_features.get("tongue_outline") is not None:
        cv2.drawContours(
            frame,
            [face_features["tongue_outline"]],
            -1,
            (80, 255, 255),
            2,
            cv2.LINE_AA,
        )


class ParticleDissolve:
    """Reveal the background through a left-to-right dissolve and drifting dust."""

    def __init__(self, person_mask, seed=None):
        mask = np.asarray(person_mask, dtype=np.float32)
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        if mask.ndim != 2:
            raise ValueError("person_mask must be a two-dimensional image mask")

        self.height, self.width = mask.shape
        rng = np.random.default_rng(seed)
        noise = rng.random(mask.shape, dtype=np.float32)
        ys, xs = np.where(mask > 0.45)
        if len(xs) == 0:
            horizontal_progress = np.linspace(
                0.0, 1.0, self.width, dtype=np.float32
            )[None, :]
            self.dissolve_thresholds = np.clip(
                horizontal_progress * 0.72 + noise * 0.28, 0.0, 1.0
            )
            self.particle_x = np.empty(0, dtype=np.float32)
            self.particle_y = np.empty(0, dtype=np.float32)
            self.particle_start = np.empty(0, dtype=np.float32)
            self.drift_left = np.empty(0, dtype=np.float32)
            self.drift_y = np.empty(0, dtype=np.float32)
            self.radii = np.empty(0, dtype=np.int32)
            self.colors = np.empty((0, 3), dtype=np.uint8)
            self.particle_offsets = {}
            self.subject_box = (0, 0, self.width, self.height)
            return

        subject_left = int(xs.min())
        subject_span = max(1, int(xs.max()) - subject_left)
        horizontal_progress = np.clip(
            (np.arange(self.width, dtype=np.float32) - subject_left) / subject_span,
            0.0,
            1.0,
        )[None, :]
        self.dissolve_thresholds = np.clip(
            horizontal_progress * 0.72 + noise * 0.28, 0.0, 1.0
        )

        particle_count = min(1000, max(180, len(xs) // 100))
        selected = rng.choice(len(xs), size=particle_count, replace=len(xs) < particle_count)
        source_x = xs[selected]
        source_y = ys[selected]
        self.particle_x = source_x.astype(np.float32)
        self.particle_y = source_y.astype(np.float32)
        self.particle_start = self.dissolve_thresholds[source_y, source_x]
        subject_width = max(1, int(xs.max()) - subject_left + 1)
        self.drift_left = rng.uniform(
            max(4.0, subject_width * 0.08), max(5.0, subject_width * 0.42), particle_count
        ).astype(np.float32)
        self.drift_y = rng.normal(
            -self.height * 0.025, max(2.0, self.height * 0.07), particle_count
        ).astype(np.float32)
        self.radii = rng.choice(
            np.array([1, 1, 1, 2, 2, 3], dtype=np.int32), particle_count
        ) * max(1, int(round(self.width / 1280)))
        self.colors = rng.integers(10, 78, size=(particle_count, 3), dtype=np.uint8)
        self.particle_offsets = {}
        for radius in np.unique(self.radii):
            self.particle_offsets[int(radius)] = np.asarray(
                [
                    (dx, dy)
                    for dy in range(-int(radius), int(radius) + 1)
                    for dx in range(-int(radius), int(radius) + 1)
                    if dx * dx + dy * dy <= int(radius) * int(radius)
                ],
                dtype=np.int32,
            )
        mask_margin = 5
        self.subject_box = (
            max(0, int(xs.min()) - mask_margin),
            max(0, int(ys.min()) - mask_margin),
            min(self.width, int(xs.max()) + mask_margin + 1),
            min(self.height, int(ys.max()) + mask_margin + 1),
        )

    def render(self, live_frame, background_plate, person_mask, progress: float):
        """Render a normalized transition frame; endpoints remain exact and testable."""
        if live_frame.shape[:2] != (self.height, self.width):
            raise ValueError("live_frame dimensions must match the initialized mask")

        linear_progress = float(np.clip(progress, 0.0, 1.0))
        if linear_progress <= 0.0:
            return live_frame.copy()

        mask = np.asarray(person_mask, dtype=np.float32)
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        if mask.shape != (self.height, self.width):
            mask = cv2.resize(mask, (self.width, self.height))
        mask = np.clip(mask, 0.0, 1.0)

        if linear_progress >= 1.0:
            return composite_invisible(live_frame, background_plate, mask)

        progress = linear_progress * linear_progress * (3.0 - 2.0 * linear_progress)

        if background_plate.shape[:2] != (self.height, self.width):
            background_plate = cv2.resize(background_plate, (self.width, self.height))

        box_left, box_top, box_right, box_bottom = self.subject_box
        region = (slice(box_top, box_bottom), slice(box_left, box_right))
        dissolve_fraction = np.clip(
            (
                progress
                - self.dissolve_thresholds[region]
                + 0.025
            )
            / 0.05,
            0.0,
            1.0,
        )
        # Keep the early breakup directional; ramp the last silhouette away near the tail.
        fade_floor = min(1.0, 2.0 * progress**3)
        dissolve_fraction = np.maximum(dissolve_fraction, fade_floor)
        mask = expand_person_mask(mask)
        mask_region = mask[region]
        output = live_frame.copy()
        output[region] = composite_invisible(
            live_frame[region],
            background_plate[region],
            mask_region * dissolve_fraction,
            expand_mask=False,
        )

        active_particles = np.flatnonzero(self.particle_start < progress)
        if active_particles.size == 0:
            return output

        phase = np.clip(
            (progress - self.particle_start[active_particles])
            / np.maximum(1e-6, 1.0 - self.particle_start[active_particles]),
            0.0,
            1.0,
        )
        positions_x = np.rint(
            self.particle_x[active_particles] - self.drift_left[active_particles] * phase
        ).astype(np.int32)
        positions_y = np.rint(
            self.particle_y[active_particles] + self.drift_y[active_particles] * phase
        ).astype(np.int32)

        active_radii = self.radii[active_particles]
        particle_opacity = 0.85 * (1.0 - 0.55 * progress)
        for radius, offsets in self.particle_offsets.items():
            group_positions = np.flatnonzero(active_radii == radius)
            if group_positions.size == 0:
                continue
            particle_indices = active_particles[group_positions]
            centers_x = positions_x[group_positions]
            centers_y = positions_y[group_positions]
            pixels_x = (centers_x[:, None] + offsets[None, :, 0]).reshape(-1)
            pixels_y = (centers_y[:, None] + offsets[None, :, 1]).reshape(-1)
            colors = np.repeat(self.colors[particle_indices], len(offsets), axis=0)
            in_bounds = (
                (pixels_x >= 0) & (pixels_x < self.width)
                & (pixels_y >= 0) & (pixels_y < self.height)
            )
            pixels_x = pixels_x[in_bounds]
            pixels_y = pixels_y[in_bounds]
            old_pixels = output[pixels_y, pixels_x].astype(np.float32)
            output[pixels_y, pixels_x] = np.clip(
                old_pixels * (1.0 - particle_opacity)
                + colors[in_bounds].astype(np.float32) * particle_opacity,
                0,
                255,
            ).astype(np.uint8)
        return output


def calculate_zoom_scale(reference_distance: float, current_distance: float) -> float:
    """Map fingertip spacing inversely to digital zoom, clamped to a useful range."""
    if reference_distance <= 0 or current_distance <= 0:
        return 1.0
    return max(MIN_ZOOM_SCALE, min(MAX_ZOOM_SCALE, reference_distance / current_distance))


def is_frame_hand(hand_landmarks, frame_width: int = 1, frame_height: int = 1) -> bool:
    """Recognize one L-shaped frame corner: index and thumb extended, others curled."""
    if hand_landmarks is None or len(hand_landmarks) < 21:
        return False

    wrist = hand_landmarks[0]

    def distance(first, second):
        return math.hypot(
            (first.x - second.x) * frame_width,
            (first.y - second.y) * frame_height,
        )

    def finger_extended(pip_index, tip_index):
        pip = hand_landmarks[pip_index]
        tip = hand_landmarks[tip_index]
        return distance(wrist, tip) > distance(wrist, pip) * 1.18

    thumb_mcp = hand_landmarks[2]
    thumb_ip = hand_landmarks[3]
    thumb_tip = hand_landmarks[4]
    index_mcp = hand_landmarks[5]
    index_tip = hand_landmarks[8]
    index_vector = (
        (index_tip.x - index_mcp.x) * frame_width,
        (index_tip.y - index_mcp.y) * frame_height,
    )
    thumb_vector = (
        (thumb_tip.x - thumb_mcp.x) * frame_width,
        (thumb_tip.y - thumb_mcp.y) * frame_height,
    )
    index_length = math.hypot(*index_vector)
    thumb_length = math.hypot(*thumb_vector)
    palm_width = distance(hand_landmarks[5], hand_landmarks[17])
    if min(index_length, thumb_length, palm_width) <= 1e-6:
        return False

    angle_cosine = (
        index_vector[0] * thumb_vector[0] + index_vector[1] * thumb_vector[1]
    ) / (index_length * thumb_length)
    thumb_extended = distance(index_mcp, thumb_tip) > distance(index_mcp, thumb_ip) * 1.18
    thumb_index_open = distance(thumb_tip, index_tip) >= palm_width
    other_fingers_curled = not any(
        finger_extended(pip_index, tip_index)
        for pip_index, tip_index in ((10, 12), (14, 16), (18, 20))
    )
    return (
        finger_extended(6, 8)
        and thumb_extended
        and thumb_index_open
        and abs(angle_cosine) <= 0.8
        and other_fingers_curled
    )


def measure_two_hand_frame(first_hand, second_hand, frame_width: int, frame_height: int):
    """Measure the span and center between the two thumb/index frame corners."""
    if first_hand is None or second_hand is None or len(first_hand) < 21 or len(second_hand) < 21:
        return None
    if not is_frame_hand(first_hand, frame_width, frame_height):
        return None
    if not is_frame_hand(second_hand, frame_width, frame_height):
        return None

    first_wrist = first_hand[0]
    second_wrist = second_hand[0]
    wrist_distance = math.hypot(
        (first_wrist.x - second_wrist.x) * frame_width,
        (first_wrist.y - second_wrist.y) * frame_height,
    )

    def palm_width(hand):
        first = hand[5]
        second = hand[17]
        return math.hypot(
            (first.x - second.x) * frame_width,
            (first.y - second.y) * frame_height,
        )

    if wrist_distance < 0.75 * max(palm_width(first_hand), palm_width(second_hand)):
        return None

    thumb_tip = mp.solutions.hands.HandLandmark.THUMB_TIP
    index_tip = mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP

    def corner_center(hand):
        thumb = hand[thumb_tip]
        index = hand[index_tip]
        return ((thumb.x + index.x) / 2.0, (thumb.y + index.y) / 2.0)

    first_center = corner_center(first_hand)
    second_center = corner_center(second_hand)
    dx = (first_center[0] - second_center[0]) * frame_width
    dy = (first_center[1] - second_center[1]) * frame_height
    distance = math.hypot(dx, dy)
    center = (
        (first_center[0] + second_center[0]) / 2.0,
        (first_center[1] + second_center[1]) / 2.0,
    )
    return distance, center


class TwoHandZoomState:
    """Calibrate and smooth zoom only while both hands form the frame gesture."""

    def __init__(self, smoothing: float = 0.3):
        self.smoothing = max(0.0, min(1.0, smoothing))
        self.reference_distance = None
        self.scale = 1.0
        self.center = (0.5, 0.5)

    def update(self, measurement):
        if measurement is None:
            self.reference_distance = None
            self.scale = 1.0
            self.center = (0.5, 0.5)
            return self.scale, self.center

        current_distance, self.center = measurement
        if current_distance <= 1.0:
            self.reference_distance = None
            self.scale = 1.0
            self.center = (0.5, 0.5)
            return self.scale, self.center

        if self.reference_distance is None:
            self.reference_distance = current_distance
        target_scale = calculate_zoom_scale(self.reference_distance, current_distance)
        self.scale = (1.0 - self.smoothing) * self.scale + self.smoothing * target_scale
        return self.scale, self.center


def digital_zoom(frame, scale: float, center=(0.5, 0.5)):
    """Zoom around a normalized focal point while keeping the output frame size."""
    height, width = frame.shape[:2]
    scale = max(MIN_ZOOM_SCALE, min(MAX_ZOOM_SCALE, float(scale)))
    if abs(scale - 1.0) < 1e-3:
        return frame.copy()

    center_x = max(0.0, min(1.0, float(center[0]))) * width
    center_y = max(0.0, min(1.0, float(center[1]))) * height

    if scale > 1.0:
        crop_width = max(1, int(width / scale))
        crop_height = max(1, int(height / scale))
        left = int(center_x - crop_width / 2)
        top = int(center_y - crop_height / 2)
        left = max(0, min(width - crop_width, left))
        top = max(0, min(height - crop_height, top))
        crop = frame[top:top + crop_height, left:left + crop_width]
        return cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)

    # Digital zoom-out cannot reveal lens area outside the original frame; use a
    # softened preview as the surround for the smaller, sharp image.
    canvas = cv2.GaussianBlur(frame, (0, 0), 12)
    small_width = max(1, int(width * scale))
    small_height = max(1, int(height * scale))
    small = cv2.resize(frame, (small_width, small_height), interpolation=cv2.INTER_AREA)
    left = max(0, min(width - small_width, int(center_x - small_width / 2)))
    top = max(0, min(height - small_height, int(center_y - small_height / 2)))
    canvas[top:top + small_height, left:left + small_width] = small
    return canvas


def is_peace_sign(hand_landmarks) -> bool:
    """Recognize index and middle extended with ring and pinky folded."""
    if hand_landmarks is None or len(hand_landmarks) < 21:
        return False
    wrist = hand_landmarks[0]

    def extended(pip_index, tip_index):
        pip = hand_landmarks[pip_index]
        tip = hand_landmarks[tip_index]
        pip_distance = math.hypot(pip.x - wrist.x, pip.y - wrist.y)
        tip_distance = math.hypot(tip.x - wrist.x, tip.y - wrist.y)
        return tip_distance > pip_distance * 1.18

    index_up = extended(6, 8)
    middle_up = extended(10, 12)
    ring_up = extended(14, 16)
    pinky_up = extended(18, 20)
    return index_up and middle_up and not ring_up and not pinky_up


class PeaceTriggeredInvisibility:
    """Keep the preview visible until a stable V sign starts a timed effect."""

    def __init__(self, trigger_hold_seconds: float = 0.8, effect_seconds: float = 5.0):
        self.trigger_hold_seconds = trigger_hold_seconds
        self.effect_seconds = effect_seconds
        self.peace_since = None
        self.activated_at = None

    @property
    def active(self) -> bool:
        return self.activated_at is not None

    @property
    def pending(self) -> bool:
        return self.peace_since is not None and not self.active

    def update(self, peace_detected: bool, now: float):
        if self.active:
            return True, now - self.activated_at >= self.effect_seconds

        if peace_detected:
            if self.peace_since is None:
                self.peace_since = now
            elif now - self.peace_since >= self.trigger_hold_seconds:
                self.activated_at = now
        else:
            self.peace_since = None

        return self.active, False

    def remaining_seconds(self, now: float) -> float:
        if not self.active:
            return 0.0
        return max(0.0, self.effect_seconds - (now - self.activated_at))


def capture_background(camera, first_frame, delay_seconds: float, window_name: str):
    """Show a step-out countdown, then median-sample a clean local background."""
    frame = first_frame
    deadline = time.monotonic() + max(0.0, delay_seconds)
    while time.monotonic() < deadline:
        remaining = max(1, math.ceil(deadline - time.monotonic()))
        preview = cv2.flip(frame, 1)
        cv2.rectangle(preview, (12, 12), (preview.shape[1] - 12, 84), (20, 20, 20), -1)
        cv2.putText(preview, "STEP OUT OF FRAME - capturing clean background",
                    (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(preview, f"Capture begins in {remaining} seconds",
                    (24, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 230, 255), 2, cv2.LINE_AA)
        cv2.imshow(window_name, preview)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            return None, None, "cancelled"
        frame = read_camera_frame(camera, attempts=3)
        if frame is None:
            return None, None, "camera stopped during the background countdown"

    samples = []
    for _ in range(15):
        frame = read_camera_frame(camera, attempts=5)
        if frame is None:
            return None, None, "camera stopped while capturing the background"
        samples.append(cv2.flip(frame, 1))
        preview = cv2.flip(frame, 1)
        cv2.putText(preview, "Capturing clean background...",
                    (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (100, 230, 255), 2, cv2.LINE_AA)
        cv2.imshow(window_name, preview)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            return None, None, "cancelled"

    background_plate = np.median(np.stack(samples, axis=0), axis=0).astype(np.uint8)
    return background_plate, frame, None


def main() -> int:
    args = parse_args()
    if args.background_delay < 0:
        print("--background-delay must be zero or greater.", file=sys.stderr)
        return 2

    mp_face_mesh = mp.solutions.face_mesh
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    mp_selfie_segmentation = mp.solutions.selfie_segmentation
    window_name = "Invisible Face + Gesture Zoom"

    camera, first_frame, camera_failures = open_camera(
        args.camera, args.width, args.height
    )
    if camera is None:
        print(
            f"No video frames received from camera {args.camera}. "
            f"Attempts: {'; '.join(camera_failures)}\n"
            "Check Windows Settings > Privacy & security > Camera and enable "
            "desktop-app access, close apps using the camera, test it in the "
            "Windows Camera app, or try --camera 1.",
            file=sys.stderr,
        )
        return 1

    previous_time = time.perf_counter()
    fps = 0.0
    effect_state = PeaceTriggeredInvisibility()
    zoom_state = TwoHandZoomState()
    face_motion = FaceMotionState()
    particle_dissolve = None

    try:
        background_plate, first_frame, calibration_error = capture_background(
            camera, first_frame, args.background_delay, window_name
        )
        if calibration_error:
            if calibration_error != "cancelled":
                print(calibration_error, file=sys.stderr)
                return 1
            return 0
        previous_time = time.perf_counter()

        with mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as face_tracker, mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as hand_tracker:
            with mp_selfie_segmentation.SelfieSegmentation(model_selection=0) as person_segmenter:
                while True:
                    if first_frame is not None:
                        frame = first_frame
                        first_frame = None
                    else:
                        frame = read_camera_frame(camera, attempts=5)
                    if frame is None:
                        print(
                            f"Camera {args.camera} stopped returning frames. "
                            "Check whether another app took control of it.",
                            file=sys.stderr,
                        )
                        return 1

                    # Mirror the preview and keep the background plate aligned.
                    frame = cv2.flip(frame, 1)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
                    face_result = face_tracker.process(rgb)
                    hand_result = hand_tracker.process(rgb)
                    rgb.flags.writeable = True

                    face_found = bool(face_result.multi_face_landmarks)
                    face_landmarks = (
                        face_result.multi_face_landmarks[0] if face_found else None
                    )
                    face_features = (
                        measure_face_features(face_landmarks, frame)
                        if face_landmarks is not None else None
                    )
                    brow_motion = face_motion.update(face_features)
                    detected_hands = hand_result.multi_hand_landmarks or []
                    hands_found = len(detected_hands)

                    measurement = None
                    if hands_found >= 2:
                        measurement = measure_two_hand_frame(
                            detected_hands[0].landmark,
                            detected_hands[1].landmark,
                            frame.shape[1],
                            frame.shape[0],
                        )
                    zoom_scale, zoom_center = zoom_state.update(measurement)

                    now = time.monotonic()
                    peace_detected = any(
                        is_peace_sign(hand.landmark) for hand in detected_hands
                    )
                    effect_active, should_quit = effect_state.update(peace_detected, now)
                    if should_quit:
                        print("Five-second invisibility effect complete; closing the tracker.")
                        break

                    is_dissolving = False
                    if effect_active:
                        segmentation_result = person_segmenter.process(rgb)
                        person_mask = segmentation_result.segmentation_mask
                        dissolve_elapsed = now - effect_state.activated_at
                        if dissolve_elapsed < PARTICLE_TRANSITION_SECONDS:
                            if particle_dissolve is None:
                                particle_dissolve = ParticleDissolve(person_mask)
                            output_frame = particle_dissolve.render(
                                frame,
                                background_plate,
                                person_mask,
                                dissolve_elapsed / PARTICLE_TRANSITION_SECONDS,
                            )
                            is_dissolving = True
                        else:
                            output_frame = composite_invisible(
                                frame, background_plate, person_mask
                            )
                    else:
                        output_frame = frame.copy()
                        if face_landmarks is not None:
                            draw_face_map(output_frame, face_landmarks)
                            draw_tongue_outline(output_frame, face_features)
                        for index, landmarks in enumerate(detected_hands):
                            mp_draw.draw_landmarks(
                                image=output_frame,
                                landmark_list=landmarks,
                                connections=mp_hands.HAND_CONNECTIONS,
                                landmark_drawing_spec=mp_draw.DrawingSpec(
                                    color=(255, 190, 60), thickness=2, circle_radius=2
                                ),
                                connection_drawing_spec=mp_draw.DrawingSpec(
                                    color=(80, 160, 255), thickness=2
                                ),
                            )
                            wrist = landmarks.landmark[mp_hands.HandLandmark.WRIST]
                            x = int(wrist.x * frame.shape[1])
                            y = int(wrist.y * frame.shape[0])
                            label = "Hand"
                            if hand_result.multi_handedness and index < len(hand_result.multi_handedness):
                                label = hand_result.multi_handedness[index].classification[0].label
                            cv2.putText(output_frame, label, (x + 8, y - 8),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                        (255, 220, 120), 2, cv2.LINE_AA)

                    output_frame = digital_zoom(output_frame, zoom_scale, zoom_center)
                    elapsed = max(now - previous_time, 1e-6)
                    instant_fps = 1.0 / elapsed
                    fps = instant_fps if fps == 0 else (0.9 * fps + 0.1 * instant_fps)
                    previous_time = now

                    cv2.rectangle(output_frame, (10, 10), (760, 224), (20, 20, 20), -1)
                    mode_text = (
                        "DISSOLVING..." if is_dissolving else
                        "INVISIBILITY ON" if effect_active else "VISIBLE PREVIEW"
                    )
                    cv2.putText(output_frame, mode_text, (22, 38),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.68,
                                (100, 190, 255) if is_dissolving else
                                (100, 240, 150) if effect_active else (235, 235, 235),
                                2, cv2.LINE_AA)
                    cv2.putText(output_frame, f"Face: {'tracked' if face_found else 'not found'}  Hands: {hands_found}  FPS: {fps:.1f}",
                                (22, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (235, 235, 235), 2, cv2.LINE_AA)
                    if face_features:
                        eye_brow_text = (
                            f"Eyes L/R {face_features['left_eye_open']:.2f}/"
                            f"{face_features['right_eye_open']:.2f}  "
                            f"Brow gap {face_features['brow_lift_left']:.2f}/"
                            f"{face_features['brow_lift_right']:.2f}"
                        )
                        expression_text = (
                            f"{face_features['expression']}  "
                            f"Mouth {face_features['mouth_open']:.2f}  "
                            f"Brows {brow_motion}"
                        )
                        tongue_text = (
                            "Tongue color cue: visible (estimate)"
                            if face_features["tongue_visible"]
                            else "Tongue color cue: not detected (estimate)"
                        )
                    else:
                        eye_brow_text = "Eyes / brows / mouth: no face landmarks"
                        expression_text = f"Expression: --  Brows: {brow_motion}"
                        tongue_text = "Tongue color cue: unavailable"
                    cv2.putText(output_frame, eye_brow_text, (22, 96),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                                (120, 235, 200), 1, cv2.LINE_AA)
                    cv2.putText(output_frame, expression_text, (22, 124),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                                (120, 220, 255), 1, cv2.LINE_AA)
                    cv2.putText(output_frame, tongue_text, (22, 152),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (190, 175, 255), 1, cv2.LINE_AA)
                    cv2.putText(output_frame, f"Zoom {zoom_scale:.2f}x  |  farther apart = out, closer = in",
                                (22, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (255, 220, 120), 2, cv2.LINE_AA)
                    if effect_active:
                        quit_text = f"Closing in {effect_state.remaining_seconds(now):.1f}s"
                    elif effect_state.pending:
                        held = now - effect_state.peace_since
                        hold_remaining = max(0.0, effect_state.trigger_hold_seconds - held)
                        quit_text = f"Hold peace sign to activate: {hold_remaining:.1f}s"
                    else:
                        quit_text = "Peace sign: dust dissolve, then invisible + quit"
                    cv2.putText(output_frame, quit_text, (22, 207),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)

                    cv2.imshow(window_name, output_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
