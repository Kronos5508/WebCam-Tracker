# Spec: `two-hand-zoom`

## Objective
Activate zoom only while both detected hands form the framing gesture: each hand has an extended thumb and index finger making an L corner, with the other fingers curled. Use the midpoint between the thumb tip and index fingertip on each hand as the two corner anchors. After the first valid two-hand frame establishes the neutral distance, increasing spacing zooms out and decreasing spacing zooms in. If either hand or pose is lost, reset zoom to 1× and require the valid two-hand pose again.

## Tech Stack
Python, OpenCV, MediaPipe Hands; no added package.

## Commands
- Run: `python face_hand_tracker.py`
- Tests: `python -m unittest discover -s tests -v`

## Project Structure
- `face_hand_tracker.py` — derive hand spacing, smooth and clamp the digital zoom transform.
- `tests/` — deterministic tests for zoom direction, bounds, and image dimensions.

## Code Style
Express direction and limits directly in a small helper:
```python
zoom = clamp(reference_distance / current_distance, 0.5, 2.5)
```

## Testing Strategy
Use synthetic thumb/index fingertip coordinates and verify both L poses are required, the corner midpoints and span are measured correctly, invalid or missing hands are rejected, losing the pose resets zoom to neutral, greater spacing yields a smaller scale, lesser spacing yields a larger scale, scale remains bounded, and transformed output retains the original dimensions.

## Boundaries
- Always: keep the zoom local to the preview; preserve a neutral 1.0x baseline.
- Ask first: control hardware lens zoom or send gestures to another application.
- Never: send hand landmarks outside the process.

## Success Criteria
- Zoom activates only when two hands each form an L-shaped thumb/index corner with the other fingers curled.
- Each valid hand's thumb/index midpoint provides one framing-corner anchor; losing either valid pose resets to 1×.
- Farther apart produces a scale below the neutral baseline; closer together produces a scale above it.
- Digital scale stays between 0.5x and 2.5x and the displayed frame keeps its original size.

## Open Questions
None; the attached reference clarifies the two-hand L-corner framing pose.
