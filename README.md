# Crow Vanish

A webcam effect inspired by Itachi's crow clone jutsu. Make a Naruto hand
sign and you burst into a flock of 3D crows, leaving an empty room. Make it again and
the crows rebuild you.

Video is processed on your computer. Nothing is recorded or uploaded.

## Run

Install [uv](https://docs.astral.sh/uv/), then run this in the project folder:

```bash
uv run crow_vanish.py
```

1. Step out of the frame for 4 seconds while the empty background is saved.
2. Come back and hold one of these signs briefly:
   - **Ram seal:** hands clasped, index and middle fingers pointing up, other fingers folded.
   - **Shadow Clone cross:** index and middle fingers out on both hands, one pair crossing the other.
3. Release the sign, then make it again to reappear.

| Key | Action |
|---|---|
| `V` | Vanish |
| `R` | Reappear |
| `Space` | Save the background again |
| `M` | Mute or unmute |
| `Q` | Quit |

Options: `--camera 1`, `--width 960 --height 540`, `--mute`, `--no-mirror`, `--debug` (prints what the hand detector sees).

## Use it in Zoom, Teams or Meet

Install [OBS](https://obsproject.com/), start and stop its virtual camera once, then run:

```bash
uv run crow_vanish.py --virtual
```

Choose **OBS Virtual Camera** in the meeting app. Your microphone stays on when you vanish.

## How it works

- MediaPipe finds your hands, eyes and silhouette.
- OpenGL (ModernGL) draws the feathers and crows, with motion blur.
- NumPy synthesises the sound, so there are no audio files.

Needs OpenGL 3.3. Developed on an Apple silicon Mac; not tested on Windows or Linux.

## Credits

Idea inspired by a reel by [nicosmartworking](https://www.instagram.com/nicosmartworking/reel/Dg752p2hWC5/).
This is an independent implementation that uses none of their code or assets. Naruto belongs to its respective owners.
