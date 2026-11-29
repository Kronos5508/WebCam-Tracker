# Capability Map: Local Webcam Effects

| Module id | Responsibility | Depends on |
|---|---|---|
| `invisibility-background` | Wait five seconds and capture a clean background plate at startup; keep the preview visible until the peace-sign trigger, then replace the segmented person with the plate for five seconds. | Existing camera capture; MediaPipe selfie segmentation; peace-sign state |
| `two-hand-zoom` | Activate only when both hands form thumb/index L-shaped frame corners with other fingers curled; map corner-center spacing to digital zoom and reset to 1× when the pose is lost. | Existing MediaPipe hand landmarks |
| `peace-sign-exit` | Recognize a held V/peace sign, activate invisibility, then end the preview cleanly after five seconds. | Existing MediaPipe hand landmarks; invisibility state; app loop |

Build order: `invisibility-background` → `two-hand-zoom` → `peace-sign-exit`. The two gesture modules share the existing hand-landmark stream. The user approved this breakdown on 2026-11-28.
