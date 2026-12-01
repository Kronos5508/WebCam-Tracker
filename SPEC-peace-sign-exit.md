# Spec: `peace-sign-exit`

## Objective
Let the user trigger invisibility by holding a peace/V sign with one hand. Recognize extended index and middle fingers with ring and pinky folded; require a brief stable hold to reduce accidental activation. The trigger starts a smooth 3.25-second dark-particle breakup into invisibility and a five-second countdown; the breakup is part of that window, after which the app exits and releases camera resources. There is no automatic exit timer before the gesture.

## Tech Stack
Python, OpenCV, and MediaPipe Hands; no added package.

## Commands
- Run: `python face_hand_tracker.py`
- Tests: `python -m unittest discover -s tests -v`

## Project Structure
- `face_hand_tracker.py` — pose classification, effect activation, timer, and quit handling.
- `tests/` — synthetic landmark tests for peace-sign and non-peace poses.

## Code Style
Keep pose recognition independent from UI and timing, returning a boolean from the landmarks:
```python
effect_active, should_quit = effect_state.update(is_peace_sign(hand_landmarks), now)
```

## Testing Strategy
Build synthetic 21-landmark hands and assert a V pose is accepted while a fist and an open hand are rejected. Manually verify the camera window closes after holding the sign.

## Boundaries
- Always: keep Q/Esc as keyboard alternatives; release camera and close OpenCV windows on exit.
- Ask first: add other exit gestures or background automation.
- Never: control OS shutdown or close unrelated applications.

## Success Criteria
- A single-hand V/peace pose is detected only when index and middle are extended and ring and pinky are folded.
- A stable hold activates the 3.25-second particle-to-invisibility transition; the program remains active for five seconds total from activation and then exits cleanly.
- Without the peace-sign trigger, the preview remains visible and does not auto-exit.

## Open Questions
None; the user clarified the peace sign activates invisibility and starts the five-second exit timer.
