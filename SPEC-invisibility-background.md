# Spec: `invisibility-background`

## Objective
Capture a clean room plate once at startup after a five-second countdown, then show the ordinary visible camera preview. When a peace sign is recognized, turn on invisibility by replacing the segmented person with that stored plate for five seconds; the app then closes. The user steps out only for the initial plate capture, not when triggering invisibility. Camera frames remain local.

## Tech Stack
Python 3.9–3.12, OpenCV, NumPy (already installed transitively), and MediaPipe 0.10.18 `SelfieSegmentation`.

## Commands
- Run: `python face_hand_tracker.py`
- Tests: `python -m unittest discover -s tests -v`
- Windows run: `.venv\\Scripts\\python.exe face_hand_tracker.py`

## Project Structure
- `face_hand_tracker.py` — webcam capture, calibration, segmentation, compositing, HUD, and cleanup.
- `tests/` — unit tests for image compositing and gesture math.
- `README.md` — installation, calibration, and troubleshooting.

## Code Style
Keep image transforms pure and testable; use descriptive helpers and explicit limits. Example:
```python
alpha = np.clip((person_mask - 0.25) / 0.5, 0.0, 1.0)
```

## Testing Strategy
Use synthetic frames/masks to assert that foreground pixels are replaced by the plate and background pixels remain unchanged. Hardware-only calibration is documented for manual verification.

## Boundaries
- Always: show a startup countdown/instruction; capture only a local background plate; leave the person visible until the trigger; release the camera and close the preview on exit.
- Ask first: save frames to disk or transmit camera data.
- Never: upload, persist, or share webcam imagery.

## Success Criteria
- A five-second startup countdown is shown before the background plate is sampled.
- Before the peace-sign trigger, the preview remains the ordinary visible camera image.
- After the trigger, person-mask pixels are composited from the startup plate while non-person pixels remain live, for five seconds before clean exit.

## Open Questions
None; the user clarified that the peace sign triggers five seconds of invisibility, then program exit.
