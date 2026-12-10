"""Snake Game: a two-tab app for students.

Step 1 (Training tab): teach the computer what your "snake controller" object looks like.
Step 2 (Testing tab):  move that object in front of the camera to play Snake.

Run with:  uv run app.py
"""

from pathlib import Path

import cv2
import gradio as gr
import numpy as np

ROOT = Path(__file__).resolve().parent
TRAINED_MODEL = ROOT / "TrainedModel.npz"  # written by the Training tab

# Training settings, fixed so students don't need to choose them.
MIN_OBJECT_PHOTOS = 5
MIN_BACKGROUND_PHOTOS = 3
MIN_SCORE = 6                 # out of 10, a weaker model is not saved
BINS = (60, 8, 8)             # how finely colours are grouped (hue, saturation, brightness)
MIN_SATURATION_GROUP = 3      # dull colours (skin, walls, shadows) are never learned
HUE_REACH = 3                 # how far from the object's main colour still counts
WEAK_COLOUR = 0.2             # colours much rarer than the main one are dropped (skin on the edges)
FRAME_WIDTH = 600
BOX_SIZE = 150                # side of the square where the object is held while training

# Game settings.
WIN_SCORE = 5
APPLE_RADIUS = 14
EAT_DISTANCE = 32             # how close the snake's head must be to eat the apple
MIN_OBJECT_AREA = 600         # smaller patches of colour are ignored
MIN_MOVE = 4
START_LENGTH = 15
GROWTH = 8


# ---------------------------------------------------------------- Camera pictures


def resize(frame):
    height = round(frame.shape[0] * FRAME_WIDTH / frame.shape[1])
    return cv2.resize(frame, (FRAME_WIDTH, height))


def box_corners(frame):
    height, width = frame.shape[:2]
    x, y = (width - BOX_SIZE) // 2, (height - BOX_SIZE) // 2
    return (x, y), (x + BOX_SIZE, y + BOX_SIZE)


def colour_bins(pixels_rgb):
    """Turns RGB pixels into the index of the colour group each one belongs to."""
    hsv = cv2.cvtColor(pixels_rgb, cv2.COLOR_RGB2HSV)
    h = hsv[..., 0].astype(int) * BINS[0] // 180
    s = hsv[..., 1].astype(int) * BINS[1] // 256
    v = hsv[..., 2].astype(int) * BINS[2] // 256
    return h, s, v


# ---------------------------------------------------------------- The model


def count_colours(photos):
    """How often each colour group shows up in the photos (as a fraction)."""
    counts = np.zeros(BINS)
    for photo in photos:
        np.add.at(counts, colour_bins(photo), 1)
    # Share each count with the neighbouring groups, so small lighting changes don't matter.
    for axis in range(3):
        left, right = np.roll(counts, 1, axis), np.roll(counts, -1, axis)
        if axis:  # hue is a circle, but saturation and brightness have two ends
            edge = [slice(None)] * 3
            edge[axis] = 0
            left[tuple(edge)] = 0
            edge[axis] = -1
            right[tuple(edge)] = 0
        counts = counts + 0.5 * (left + right)
    return counts / max(counts.sum(), 1)


def learn(object_photos, background_photos):
    """Returns a table that says, for every colour group, "is this the object?"."""
    obj = count_colours(object_photos)
    background = count_colours(background_photos)
    table = (obj > 0.001) & (obj > 2 * background)
    table[:, :MIN_SATURATION_GROUP] = False
    # Keep only the object's main colour, so fingers or clothes in the box are not learned too.
    strength = (obj * table).sum(axis=(1, 2))
    distance = np.abs(np.arange(BINS[0]) - strength.argmax())
    table[np.minimum(distance, BINS[0] - distance) > HUE_REACH] = False
    table[strength < WEAK_COLOUR * strength.max()] = False
    return table


def test_score(object_photos, background_photos):
    """Learns from all photos but one of each kind, then checks the two it has not seen."""
    scores = []
    for i in range(max(len(object_photos), len(background_photos))):
        o = i % len(object_photos)
        b = i % len(background_photos)
        table = learn(
            object_photos[:o] + object_photos[o + 1:],
            background_photos[:b] + background_photos[b + 1:],
        )
        found = table[colour_bins(object_photos[o])].mean()
        ignored = 1 - table[colour_bins(background_photos[b])].mean()
        scores.append((found + ignored) / 2)
    return float(np.mean(scores))


def load_table():
    if not TRAINED_MODEL.exists():
        return None
    with np.load(TRAINED_MODEL) as data:
        table = data["table"]
    return table if table.shape == BINS else None  # a model from an older version must be retrained


def find_object(frame, table):
    """Returns (centre of the object or None, mask of the pixels that look like it)."""
    mask = table[colour_bins(cv2.GaussianBlur(frame, (7, 7), 0))].astype(np.uint8) * 255
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None, mask
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_OBJECT_AREA:
        return None, mask
    moments = cv2.moments(largest)
    centre = (int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"]))
    return centre, mask


# ---------------------------------------------------------------- Messages


def card(title, text, colour="#f8fafc", border="#e2e8f0"):
    return (
        f'<div class="card" style="padding:18px;border-radius:14px;text-align:center;'
        f'background:{colour};border:2px solid {border}">'
        f'<div style="font-size:1.4em;font-weight:bold">{title}</div>'
        f'<div style="font-size:1.1em;margin-top:6px">{text}</div></div>'
    )


def good(title, text):
    return card(title, text, "#ecfdf5", "#10b981")


def bad(title, text):
    return card(title, text, "#fef2f2", "#ef4444")


NOT_TRAINED = bad(
    "Test failed: your model is not trained yet",
    "Go to the <b>1. Training</b> tab, teach the computer about your object, then come back.",
)


# ---------------------------------------------------------------- Training tab


def new_photos():
    return {"object": [], "background": []}


def counter(photos):
    return card(
        "Photos so far",
        f"Your object: <b>{len(photos['object'])}</b> of {MIN_OBJECT_PHOTOS}"
        f"&nbsp;&nbsp;|&nbsp;&nbsp;Background: <b>{len(photos['background'])}</b> of {MIN_BACKGROUND_PHOTOS}",
    )


def training_preview(frame):
    if frame is None:
        return None, None
    frame = resize(frame)
    shown = frame.copy()
    cv2.rectangle(shown, *box_corners(shown), (0, 255, 0), 3)
    return shown, frame


def take_photo(kind, frame, photos):
    if frame is None:
        raise gr.Error("Turn on the camera first (press the record button on the camera).")
    if kind == "object":
        (x1, y1), (x2, y2) = box_corners(frame)
        pad = BOX_SIZE // 5  # use the middle of the box, where the object surely is
        photo = frame[y1 + pad:y2 - pad, x1 + pad:x2 - pad]
    else:
        photo = frame
    photos = {**photos, kind: photos[kind] + [photo[::3, ::3].copy()]}
    return photos, counter(photos)


def train(photos):
    objects, backgrounds = photos["object"], photos["background"]
    if len(objects) < MIN_OBJECT_PHOTOS or len(backgrounds) < MIN_BACKGROUND_PHOTOS:
        raise gr.Error(
            f"Take at least {MIN_OBJECT_PHOTOS} photos of your object and "
            f"{MIN_BACKGROUND_PHOTOS} photos of the background first."
        )
    out_of_10 = round(test_score(objects, backgrounds) * 10)
    table = learn(objects, backgrounds)
    if out_of_10 < MIN_SCORE or not table.any():
        TRAINED_MODEL.unlink(missing_ok=True)
        return bad(
            "The computer is still confused",
            f"It only got {out_of_10} out of 10. Press <b>Start over</b> and use a brightly coloured object "
            "that is a different colour from your clothes and your room.",
        )
    np.savez(TRAINED_MODEL, table=table)
    return good(
        "Your model is ready!",
        f"On photos it had not learned from, it scored <b>{out_of_10} out of 10</b>.<br>"
        "Now go to the <b>2. Testing</b> tab to play!",
    )


def start_over():
    TRAINED_MODEL.unlink(missing_ok=True)
    photos = new_photos()
    return photos, counter(photos), card("Start again", "Take new photos, then press <b>Train my model</b>.")


# ---------------------------------------------------------------- Testing tab


def new_game():
    return {"on": False, "score": 0, "apple": None, "snake": [], "table": None}


def place_apple(frame, head):
    height, width = frame.shape[:2]
    while True:
        apple = (int(np.random.randint(60, width - 60)), int(np.random.randint(80, height - 60)))
        if head is None or np.hypot(apple[0] - head[0], apple[1] - head[1]) > 120:
            return apple


def play_frame(frame, game):
    """Moves the snake in one camera picture and draws the game on it."""
    head, _ = find_object(frame, game["table"])
    shown = frame.copy()
    won = game["score"] >= WIN_SCORE
    if game["apple"] is None:
        game["apple"] = place_apple(frame, head)

    if head is not None and not won:
        snake = game["snake"]
        if snake:  # glide towards the object, which hides the small shakes of the camera
            head = tuple(int(round(0.7 * new + 0.3 * old)) for new, old in zip(head, snake[-1]))
        if not snake or np.hypot(head[0] - snake[-1][0], head[1] - snake[-1][1]) > MIN_MOVE:
            snake.append(head)
        del snake[:-(START_LENGTH + GROWTH * game["score"])]
        if np.hypot(head[0] - game["apple"][0], head[1] - game["apple"][1]) < EAT_DISTANCE:
            game["score"] += 1
            game["apple"] = place_apple(frame, head)
            won = game["score"] >= WIN_SCORE

    for start, end in zip(game["snake"], game["snake"][1:]):
        cv2.line(shown, start, end, (0, 200, 0), 8)
    if head is not None:
        cv2.circle(shown, head, 10, (255, 255, 0), -1)
    if not won:
        cv2.circle(shown, game["apple"], APPLE_RADIUS, (255, 0, 0), -1)

    cv2.putText(shown, f"Score: {game['score']}/{WIN_SCORE}", (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
    if won:
        cv2.putText(shown, "YOU WIN!", (130, frame.shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 255, 0), 6)
    elif head is None:
        cv2.putText(shown, "Show me your object!", (15, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    return shown


def start_game():
    table = load_table()
    if table is None:
        return new_game(), NOT_TRAINED
    game = {**new_game(), "on": True, "table": table}
    return game, good("Test started!", f"Move your object to guide the snake. Eat {WIN_SCORE} apples to win.")


def game_stream(frame, game):
    if frame is None:
        return None, game
    frame = resize(frame)
    if not game["on"]:
        return frame, game
    return play_frame(frame, game), game


# ---------------------------------------------------------------- Page


# Keep card text black: the cards have light backgrounds, even when the browser is in dark mode.
CSS = """
.card, .card * { color: #000 !important; }
.screen { position: relative; max-width: 640px; width: 100%; margin: 0 auto; }
.screen .overlay { position: absolute; top: 0; left: 0; width: 100%; z-index: 10; pointer-events: none; }
.screen .overlay:not(:has(img)) { display: none; }
/* The drawn picture must cover the video exactly. */
.screen .overlay .image-container, .screen .overlay .image-container button,
.screen .overlay .image-frame { width: 100% !important; height: auto !important; padding: 0 !important; }
.screen .overlay img { width: 100% !important; height: auto !important; max-height: none !important; }
"""

# A smaller camera picture is quicker to send, so the game lags less.
SMALL_CAMERA = gr.WebcamOptions(constraints={"video": {"width": 640, "height": 480}})


def camera_screen():
    """One window that shows the camera, with the drawings on top of it."""
    with gr.Column(elem_classes="screen"):
        camera = gr.Image(sources=["webcam"], streaming=True, type="numpy", show_label=False,
                          webcam_options=SMALL_CAMERA)
        view = gr.Image(interactive=False, show_label=False, format="jpeg", elem_classes="overlay",
                        show_download_button=False, show_fullscreen_button=False)
    return camera, view

with gr.Blocks(title="Snake Game", css=CSS) as demo:
    gr.Markdown(
        "# Teach a Computer, then Play Snake!\n"
        "First **teach** the computer in the Training tab, then **test** it in the Testing tab."
    )

    with gr.Tab("1. Training"):
        gr.Markdown(
            "### Step 1: Teach the computer\n"
            "Choose a **brightly coloured object**, like a green ball or a red bottle cap. "
            "It will be your snake controller.\n\n"
            "1. Turn on the camera.\n"
            f"2. Hold your object so it **fills the green box**. Press **Photo of my object** "
            f"{MIN_OBJECT_PHOTOS} times. Tilt it a little each time.\n"
            f"3. Put your object away. Press **Photo of the background** {MIN_BACKGROUND_PHOTOS} times or more. "
            "**Show your face and your empty hands** in these photos, so the computer learns they are "
            "not the object.\n"
            "4. Press **Train my model**.\n\n"
            "*Why does the computer also need to see photos **without** your object?*"
        )
        photos = gr.State(new_photos())
        train_frame = gr.State(None)
        train_cam, train_view = camera_screen()
        photo_count = gr.HTML(counter(new_photos()))
        with gr.Row():
            object_btn = gr.Button("Photo of my object")
            background_btn = gr.Button("Photo of the background")
        train_btn = gr.Button("Train my model", variant="primary", size="lg")
        reset_btn = gr.Button("Start over", size="sm")
        train_status = gr.HTML()

        train_cam.stream(training_preview, train_cam, [train_view, train_frame],
                         stream_every=0.15, time_limit=600, concurrency_limit=None)
        object_btn.click(lambda f, p: take_photo("object", f, p), [train_frame, photos], [photos, photo_count])
        background_btn.click(lambda f, p: take_photo("background", f, p), [train_frame, photos],
                             [photos, photo_count])
        train_btn.click(train, photos, train_status)
        reset_btn.click(start_over, outputs=[photos, photo_count, train_status])

    with gr.Tab("2. Testing") as testing_tab:
        gr.Markdown(
            "### Step 2: Test your model\n"
            "Turn on the camera and press **Start test**. Move your object to eat the red apples!\n\n"
            "*Try a different object. Can the computer still find it? Why or why not?*"
        )
        game = gr.State(new_game())
        game_cam, game_view = camera_screen()
        start_btn = gr.Button("Start test", variant="primary", size="lg")
        game_status = gr.HTML()

        start_btn.click(start_game, outputs=[game, game_status])
        game_cam.stream(game_stream, [game_cam, game], [game_view, game],
                        stream_every=0.1, time_limit=600, concurrency_limit=None)
        # Opening the tab again ends the old game, so a retrained model is picked up.
        testing_tab.select(lambda: (new_game(), "" if TRAINED_MODEL.exists() else NOT_TRAINED),
                           outputs=[game, game_status])


if __name__ == "__main__":
    demo.launch()
