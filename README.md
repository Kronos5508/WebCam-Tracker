# Local Face + Hand Tracker

A small Python webcam demo that tracks face contours and up to two hands in real time. It uses MediaPipe and OpenCV, runs locally, and does not send camera frames anywhere. TouchDesigner is not required.

## Requirements

- Python 3.9–3.12 recommended
- A webcam
- Camera permission granted to your terminal/Python app

## Install and run

Open a terminal in this folder. Create an isolated Python environment, activate it, install dependencies, then launch the tracker.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python face_hand_tracker.py
```

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe face_hand_tracker.py
```

Using the virtual-environment Python directly avoids changing packages in your global Python installation and does not require enabling PowerShell script activation.

## Using the effects

When the preview opens, step completely out of camera view during the **five-second countdown**. The script then samples the empty room to create a temporary background plate; step back into view after it finishes. The plate stays in memory only and is not saved. Keep the camera still and avoid changing the room lighting for the best invisibility effect. If you need more time, run `python face_hand_tracker.py --background-delay 8` (on Windows without activating the environment, use `.\.venv\Scripts\python.exe face_hand_tracker.py --background-delay 8`).

After background capture, the preview stays visible. The face map displays a denser mesh with highlighted face outline, eyes/irises, brows, and lips; the HUD reports eye openness, brow spacing and movement, and basic mouth/expression cues. Brow spacing is shown as a measurement, but by itself is not treated as a raised-brow expression; brow motion is reported separately. The tongue indicator is a best-effort color cue inside the mouth and in a narrow region just below the lower lip; detected protruding color is outlined in the preview. This is not a detailed tongue mesh or guaranteed classifier and can be affected by lighting, skin/lip color, or occlusion. Make the two-hand framing gesture shown in the reference: on **both hands**, extend the thumb and index finger into an L-shaped corner and curl the other fingers. Zoom responds only while both hands form that pose; it measures between the two corner centers. Move your hands farther apart to zoom out and closer together to zoom in. If either hand leaves the pose, zoom resets to 1×. The first valid two-hand reading is the neutral zoom reference. When you want the invisibility effect, show a **peace/V sign**. The 3.25-second dark-particle breakup gradually erodes the silhouette and blows off to the left; then you remain invisible against the startup background for the rest of the same five-second window, after which the program closes. You do not need to leave the frame again when triggering the effect. Zoom is digital; zooming out uses a softened surround because software cannot reveal anything beyond the webcam's original field of view.

Hold the **peace/V sign** (index and middle fingers up, ring and pinky folded) briefly to activate invisibility; the program exits five seconds after activation. **Q** or **Esc** exits immediately from the preview window. To select another camera, use `python face_hand_tracker.py --camera 1`; optional capture size: `--width 640 --height 480`.

## Troubleshooting

- **Could not open camera:** allow camera access for the terminal/Python in your OS privacy settings, close apps that may already be using the camera, then try `--camera 1`.
- **Camera opens but no frames arrive (Windows):** the script tries DirectShow and Media Foundation automatically. Test the webcam in the Windows Camera app; in **Settings > Privacy & security > Camera**, enable camera access and desktop-app access; close Zoom, Teams, browsers, or other camera apps; then try `--camera 1`.
- **You remain visible after the peace sign:** the effect starts only after the peace sign is held briefly. Step fully out during the startup countdown so the captured plate is empty; if the camera or lighting changes afterward, restart the script to capture a new plate.
- **Zoom does not respond:** make sure both hands are well lit and fully visible, including each thumb and index fingertip; keep the two L-shaped corners apart enough for the camera to track them.
- **No preview window:** run it from a normal desktop terminal, not a headless shell or notebook.
- **Dependency install fails:** use Python 3.9–3.12 and create a fresh virtual environment before installing.
- **Slow preview:** lower the requested size, for example `python face_hand_tracker.py --width 640 --height 480`.

The face mesh is limited to one face and hand tracking supports up to two hands. Segmentation, background capture, hand tracking, and image compositing run locally; no camera frames are sent to a service.
