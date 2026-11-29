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


def composite_invisible(live_frame, background_plate, person_mask):
    """Replace the segmented person with the captured background plate."""
    height, width = live_frame.shape[:2]
    if background_plate.shape[:2] != (height, width):
        background_plate = cv2.resize(background_plate, (width, height))
    if person_mask.shape[:2] != (height, width):
        person_mask = cv2.resize(person_mask, (width, height))

    alpha = np.clip((person_mask.astype(np.float32) - 0.25) / 0.5, 0.0, 1.0)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.2)[:, :, None]
    blended = live_frame.astype(np.float32) * (1.0 - alpha)
    blended += background_plate.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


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

                    if effect_active:
                        segmentation_result = person_segmenter.process(rgb)
                        output_frame = composite_invisible(
                            frame, background_plate, segmentation_result.segmentation_mask
                        )
                    else:
                        output_frame = frame.copy()
                        if face_result.multi_face_landmarks:
                            for landmarks in face_result.multi_face_landmarks:
                                mp_draw.draw_landmarks(
                                    image=output_frame,
                                    landmark_list=landmarks,
                                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                                    landmark_drawing_spec=None,
                                    connection_drawing_spec=mp_draw.DrawingSpec(
                                        color=(80, 220, 130), thickness=1, circle_radius=1
                                    ),
                                )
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

                    cv2.rectangle(output_frame, (10, 10), (555, 158), (20, 20, 20), -1)
                    mode_text = "INVISIBILITY ON" if effect_active else "VISIBLE PREVIEW"
                    cv2.putText(output_frame, mode_text, (22, 38),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.68,
                                (100, 240, 150) if effect_active else (235, 235, 235),
                                2, cv2.LINE_AA)
                    cv2.putText(output_frame, f"Face: {'tracked' if face_found else 'not found'}  Hands: {hands_found}  FPS: {fps:.1f}",
                                (22, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (235, 235, 235), 2, cv2.LINE_AA)
                    cv2.putText(output_frame, f"Zoom {zoom_scale:.2f}x  |  farther apart = out, closer = in",
                                (22, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (255, 220, 120), 2, cv2.LINE_AA)
                    if effect_active:
                        quit_text = f"Closing in {effect_state.remaining_seconds(now):.1f}s"
                    elif effect_state.pending:
                        held = now - effect_state.peace_since
                        hold_remaining = max(0.0, effect_state.trigger_hold_seconds - held)
                        quit_text = f"Hold peace sign to activate: {hold_remaining:.1f}s"
                    else:
                        quit_text = "Peace sign: invisible for 5 seconds, then quit"
                    cv2.putText(output_frame, quit_text, (22, 120),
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
