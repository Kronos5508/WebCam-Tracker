# Capability Map: Local Webcam Effects

| Module id | Responsibility | Depends on |
|---|---|---|
| `invisibility-background` | Wait five seconds and capture a clean background plate at startup; keep the preview visible until the peace-sign trigger, play a smooth 3.25-second left-drifting particle breakup with an expanded person matte, then replace the segmented person with the plate until the five-second trigger window ends. | Existing camera capture; MediaPipe selfie segmentation; peace-sign state |
| `face-feature-mapping` | Draw a denser one-face mesh with highlighted outline, eyes/irises, brows, and lips; expose normalized eye, brow, mouth, and basic expression cues; show brow motion separately from static brow spacing; add a best-effort tongue-color cue in the mouth and narrow lower-lip region with a visible protrusion outline. | Existing refined MediaPipe FaceMesh stream |
| `two-hand-zoom` | Activate only when both hands form thumb/index L-shaped frame corners with other fingers curled; map corner-center spacing to digital zoom and reset to 1× when the pose is lost. | Existing MediaPipe hand landmarks |
| `peace-sign-exit` | Recognize a held V/peace sign, activate invisibility, then end the preview cleanly after five seconds. | Existing MediaPipe hand landmarks; invisibility state; app loop |

Build order: `invisibility-background` → `face-feature-mapping` → `two-hand-zoom` → `peace-sign-exit`. Face and gesture modules share their existing landmark streams; the face mesh is suppressed while the invisibility effect is active. The user approved the five-second exit window and 30%-slower transition on 2026-11-30.
