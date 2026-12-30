# Monologue framing and frame QA

Offline preview only. No Gemini, no paid image model.

## Framing

The compositor keeps the whole head in frame, including hair and forehead. `Scene._keep_head_in_frame` uses the opaque head box, not the empty margin of a full-canvas layer. Mouth sprites scale to that head ink width. A full 640 px canvas used to make `scale_mouth_to_face` treat a normal viseme as tiny and grow it across the face.

## Background

`Scene` loads parallax plates through `stage_scene.preview_plates`, which maps the request to a built-in scenario and asks `illustrated_scene.preview_plates` for the illustrated set. Preview never opens the painter. A painted PNG is used only when one is already on disk and every paid gate is open; this path does not call Gemini.

A photographed plate is keyed off its black stage before it is scaled. `dock.key_backdrop` caches that key by image id, so each resized layer is copied before the next key can reuse a freed id and paste the unscaled head back. A camera-warped front can leave the border transparent and the black card opaque; the compositor paints that transparent border black so the same key still reaches the card.

## Debug overlay

Head and mouth boxes draw only when `ANIMIND_SCENE_DEBUG=1`. Production frames have no red or green outline.

## Frame QA

`frameqa.picture_faults` fails a frame when:

- a logged head box is cut by the frame
- pure red, green or cyan debug outlines are present
- the head box is a grey silhouette (missing rig)
- both top corners are empty, so the set is missing

Skin-filled mouth fixtures and the dark studio floor stay outside those gates.
