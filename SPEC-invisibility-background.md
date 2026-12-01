# Spec: `invisibility-background`

## Objective
Capture a clean room plate once at startup after a five-second countdown, then show the ordinary visible camera preview. When a peace sign is recognized, show a smooth 3.25-second dark-dust disintegration from the person silhouette, with particles drifting left and a slightly expanded matte to cover edge fringes. After the transition, replace the segmented person with the stored plate for the remainder of the same five-second trigger window, then close the app. The user steps out only for the initial plate capture, not when triggering invisibility. Camera frames remain local.

## Tech Stack
Python 3.9–3.12, OpenCV, NumPy (already installed transitively), and MediaPipe 0.10.18 `SelfieSegmentation`.

## Commands
- Run: `python face_hand_tracker.py`
- Tests: `python -m unittest discover -s tests -v`
- Windows run: `.venv\\Scripts\\python.exe face_hand_tracker.py`

## Project Structure
- `face_hand_tracker.py` — webcam capture, calibration, segmentation, compositing, particle transition, HUD, and cleanup.
- `tests/` — unit tests for compositing, particle transition, and gesture math.
- `README.md` — installation, calibration, and troubleshooting.

## Code Style
Keep image transforms pure and testable; use descriptive helpers and explicit limits. Example:
```python
alpha = np.clip((person_mask - 0.25) / 0.5, 0.0, 1.0)
```

## Testing Strategy
Use synthetic frames/masks and landmarks to assert that foreground and a narrow edge fringe are replaced by the plate, distant background pixels remain unchanged, transition endpoints and 3.25-second timing are correct, deterministic particles appear only during the transition, and face feature ratios respond to synthetic geometry. Hardware-only calibration and face appearance are documented for manual verification.

## Boundaries
- Always: show a startup countdown/instruction; capture only a local background plate; leave the person visible until the trigger; release the camera and close the preview on exit.
- Ask first: save frames to disk or transmit camera data.
- Never: upload, persist, or share webcam imagery.

## Success Criteria
- A five-second startup countdown is shown before the background plate is sampled.
- Before the peace-sign trigger, the preview remains the ordinary visible camera image.
- After the trigger, a smooth 3.25-second left-drifting dark-particle breakup plays without a bright body-edge fringe, then person-mask pixels are composited from the startup plate while non-person pixels remain live until five seconds after activation and clean exit.

## Open Questions
None; the user clarified that the peace sign triggers five seconds of invisibility, then program exit.
