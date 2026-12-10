# Snake Game: Teach a Computer, then Play

A camera game for students. You teach the computer what your "snake controller" object looks like, then move it to play Snake.

## Run it

Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv run app.py
```

Open the address it prints (usually http://127.0.0.1:7860) and allow the camera.

## Play

1. **Training:** take 5 photos of a brightly coloured object and 3 photos of the background (with your face and hands in them), then press **Train my model**.
2. **Testing:** turn on the camera, press **Start test**, and move your object to eat 5 apples.

Testing stays locked until a model is trained. A bright green or blue object works best.

`Snake Game.py` is the earlier desktop version, which tracks green objects only.
