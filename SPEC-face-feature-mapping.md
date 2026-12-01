# Spec: Face Feature Mapping

## Objective
Expand the existing one-face contour preview into a denser live face map with highlighted face outline, eyes/irises, eyebrows, and lips. Surface normalized eye openness, brow-to-eye spacing and brow movement, mouth openness, and a small set of expression cues. Add a best-effort tongue-visible cue using color inside the inner-mouth region and a narrow region immediately below the lower lip; outline a detected protruding color patch in the preview. This is not a tongue mesh or a reliable anatomical tracker. Keep all camera processing local and omit the mesh overlay while the invisibility effect is active.

## Tech Stack and Commands
Use the project's existing Python 3.9–3.12, MediaPipe 0.10.18 FaceMesh, OpenCV, and NumPy dependencies; do not add a model download or new package. Verify with `python -m unittest discover -s tests -v`, `python -m py_compile face_hand_tracker.py tests/test_effects.py`, and `python face_hand_tracker.py --help`.

## Design
Reuse the current refined MediaPipe FaceMesh stream. Draw a thin tessellation plus brighter feature contours in the visible preview. Compute normalized feature ratios from stable FaceMesh landmark indices; show brow spacing as a measurement and use relative brow motion for brow movement rather than labeling a relaxed face from a fixed absolute spacing threshold. Use a conservative HSV color cue in the inner-mouth polygon and a narrow lower-lip extension region for tongue visibility. Outline a detected protruding color patch, while explicitly treating it as a color estimate. Keep calculation helpers independent of camera capture so synthetic landmarks and frames can test them. Continue suppressing facial mesh drawing while the invisibility effect is active.

## Boundaries
- Always: preserve the startup background capture, peace-sign trigger, two-hand zoom, five-second post-trigger exit, and local-only frame processing.
- Always: set particle transition duration to 3.25 seconds (30% slower than 2.5 seconds) while keeping the five-second window.
- Never: claim a detailed tongue mesh or guaranteed tongue classification from standard FaceMesh; describe the color cue as best-effort.
- Never: commit changes unless the user asks.

## Success Criteria
- The transition lasts 3.25 seconds and remains within the existing five-second exit window.
- The visible preview shows the face outline and denser facial landmarks, with eyes, brows, and lips visually distinguished.
- HUD signals expose eye openness, brow spacing/motion, basic mouth-expression cues, and an explicitly best-effort tongue-visible estimate.
- Relaxed brow/eye spacing alone does not label the expression as `BROWS RAISED`; a color-detected tongue patch immediately below the lower lip is detected and outlined in a synthetic preview, while warm color outside the mouth/tongue region is ignored.
- Synthetic tests cover normalized face ratios, expression selection, brow-motion direction, and tongue color-cue behavior.
- Existing unit tests, compilation, CLI help, and MediaPipe synthetic-frame checks continue to pass. Physical webcam appearance remains a manual validation item.
