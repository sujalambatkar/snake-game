# Snake Game: Teach a Computer to See Colors

A teaching web app based on "Application 6 – Snake Game" (Applied AI course). Students play Snake with a **green object and a webcam**, and see step by step how the computer finds colors.

Everything is in one file: [index.html](index.html). No backend, no build step, no model file. Camera frames are processed in the browser and are never sent anywhere or saved. The camera permission is requested only when the student clicks "Start camera".

## What it teaches

- **Computer vision basics:** a camera frame is a grid of pixels (RGB numbers).
- **RGB vs. HSV:** Hue (which color), Saturation (how strong), Value (how bright).
- **Thresholds and masks:** choose a color range, and see exactly which pixels match.
- **Noise removal:** erode/dilate and a minimum object size.
- **Tracking:** find the biggest blob and use its center (x, y).
- **Computer logic:** direction, eating, growing, collisions, score.
- **Honesty about "AI":** the computer "learns" by being *told* which color range to look for. There is no neural network.

## Run it

Open `index.html` in Chrome, Edge or Firefox. If the browser blocks the camera on `file://`, serve the folder:

```bash
python3 -m http.server 8000
# then open http://localhost:8000
```

No camera? Use "Use the sample picture" (move the mouse over the board in Step 4 to move the green ball), upload a picture, or play with the arrow keys / WASD.

## The 4 steps

1. **Understand the problem:** Snake rules, AI vs. Computer Logic.
2. **Data acquisition:** live camera or picture, zoomed pixel grid with RGB under the mouse.
3. **Train:** (a) HSV picker, (b) H/S/V sliders + live mask, (c) noise removal before/after, (d) tracking green and red, (e) click-to-calibrate.
4. **Test and play:** the game, a "How the computer decided" panel, and speed/apples/target-score controls.

Function names match the course blocks: `setupGame, startCamera, captureFrame, drawApple, detectColor, moveSnake, checkAte, drawSnake, updateScore, gameOver`.

## Where this differs from the course version

I compared against the original course program (`Snake Game.py`, no longer in this folder). Differences:

| | Course code | This web app |
|---|---|---|
| Green HSV | (29,86,18)–(93,255,255) | Same default. A preset for the other slide ("hue 35–85") is included. The values are adjustable. |
| Hue scale | OpenCV 0–179 | Same, and the UI also shows degrees (OpenCV hue × 2). |
| Snake | A free trail of past positions | A grid snake that moves one square per tick (**added**) |
| Direction | None. The snake follows the object. | **Added:** Swipe mode (movement of the green object) or Follow mode |
| Game over | Win at 5 apples (`MAX_SCORE`). No wall or self-collision. | Wall and self-collision end the game (**added**). Target score is a setting, default 5. 0 = endless. |
| Red | Only drawn as the apple | A real red detector (hue 0–10 and 170–179) is shown in Step 3d for teaching (**added**) |
| Blur | Gaussian 11×11 | Not used. Erode/dilate + minimum radius only. |
| Blob size test | `minEnclosingCircle` radius > 10 at 600 px width | Radius of a circle with the same area, ≥ 5 at 320 px width (adjustable) |
| Detection | OpenCV (`cv2`) | Plain JS per-pixel HSV on a 320×240 frame |
| Quit | `q` | `Q` or the Stop button stops the *game*. "Stop camera" is a separate button. |

## Try this (5 experiments)

1. In Step 3b, drag **Saturation lower** up to 200. What disappears from the mask? Why?
2. Switch between the **course values** and the **"hue 35–85"** preset. Does a green object near the edge of the range still count?
3. Turn **Remove noise** off in 3c. Count the white pixels before and after. Then raise "Smallest object radius" until your real object disappears.
4. Hold a **red** object in front of the camera in 3d. Why does red need two hue bands?
5. In Step 4, switch **Swipe** to **Follow** and compare. Then set the target score to 0 and speed to 10. How long can you survive?

## Notes and limits

- Use a solid green object, plain background, good light in front of you, and no other green or red things in view.
- Direction logic is my design (the course has none). In Swipe mode a move of at least 18 px (in the 320 px frame) within 0.3 s counts as a swipe, and the snake can't turn 180°. The snake waits for the first direction before it moves.
