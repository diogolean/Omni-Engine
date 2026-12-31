# Face landmarks

`products.animind_core.landmarks` finds the points a puppet needs on any
character plate: a photograph, a cartoon, or a charge. It does not write a
pack and it does not call the matrix. The matrix can import the provider
when it is ready.

## Detect

```python
from products.animind_core.landmarks import detect

marks = detect(image_rgba, view="front")
```

`image_rgba` is a Pillow image or an `HxWx3` / `HxWx4` array. `view` is
`front`, `three_quarter_left`, `three_quarter_right` or `profile`. Pack ids
`left` and `right` are accepted.

The result is a `FaceLandmarks` record in **pixels of the image that was
passed in**, each point with a confidence:

- centre, pupil and contour of each eye (`left_eye`, `right_eye`, screen order)
- both brows
- nose tip, mouth corners, mouth centre (or the empty mouth area under a moustache)
- chin, face axis, head width and head height

The same pixels always give the same points. MediaPipe Face Landmarker runs
on CPU. When the mesh misses, or the plate is a profile the mesh does not
see, a line-and-colour fallback runs, with an OpenCV Haar cascade as a
second open detector for the crop. No paid API is called.

The Tasks model is cached at `outputs/animind/_tmp/face_landmarker.task`, or at
`MEDIAPIPE_FACE_LANDMARKER_TASK`. It is never stored in git.

## Anchors the matrix can call

```python
from products.animind_core.landmarks import browAnchor, detect, eyeAnchor, mouthAnchor

marks = detect(head_rgba, "three_quarter_left")
mouth = mouthAnchor(marks)   # or mouthAnchor(head_rgba, "three_quarter_left")
eyes = eyeAnchor(marks)
brows = browAnchor(marks)
```

`mouthAnchor` returns `seat`, `center`, `left`, `right`, `nose`, `chin`,
`width`, `empty`, `confidence`. The seat sits on the nose-tip column, 37.5%
of the way to the chin, matching `animind.matrix.v1`. A profile keeps the
seat on the mouth centre, behind the nose tip.

`eyeAnchor` and `browAnchor` return `left` and `right` in screen order.

This package does not import `products.animind_core.matrix`. Wiring the
provider into placement is a later change on the matrix branch.

## Overlay

```python
from products.animind_core.landmarks import draw_overlay, save_overlay
```

Review dumps belong under `/opt/cursor/artifacts/` or `outputs/`, never in git.
