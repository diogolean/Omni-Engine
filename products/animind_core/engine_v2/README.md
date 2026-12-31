# Animind engine v2

Turn three mouthless character plates (front, three-quarter left, three-quarter right) into a complete character matrix in one pass. The engine runs locally with Pillow, NumPy and OpenCV; rendering the optional test video also requires ffmpeg. The output uses the existing \`animind.matrix.v1\` pack format.

## Modules

- \`mouth_place.py\`: finds the free mouth space, composites mouths and measures placement quality.
- \`mouth_synth.py\`: draws 15 transparent mouths matching the plate: visemes A–H and X, plus happy, sad, angry, surprised, thoughtful and smug.
- \`matrix_build.py\`: builds the full matrix, including mouths, expressions, eyes, blinks and eyebrows.
- \`gates_v2.py\`: runs the official matrix gates, adds brow and eye checks, and accounts for mustaches and beard openings.

## Usage

Run from the repository root:

\`\`\`bash
python products/animind_core/engine_v2/matrix_build.py \
  --name character \
  --front front.png --left left.png --right right.png \
  --out outputs/character
\`\`\`

\`python -m products.animind_core.engine_v2.matrix_build\` works too. The output contains \`character.json\`, \`views/\`, \`matrix.json\` (gate report), \`matrix_sheet.png\` and a six-second test video. Add \`--skip-video\` to skip the video. \`--mouth-scale\` optionally changes mouth size.

The command replaces an existing output directory, so always use a dedicated directory that does not contain the input plates. Gate failures are reported in the summary and \`matrix.json\`; the builder still exits with status 0.

Mouths are synthesized by default. Only if synthesis is unavailable or fails, \`--mouth-source <puppet_dir>\` supplies fallback mouths from \`<puppet_dir>/views/front/\`. No fallback art is bundled.

Single-image tools:

\`\`\`bash
python -m products.animind_core.engine_v2.mouth_synth --plate front.png --view front --out outputs/mouths
python -m products.animind_core.engine_v2.mouth_place --plate front.png --view front --mouth outputs/mouths/D.png --out outputs/placed.png --json
python -m products.animind_core.engine_v2.mouth_place --benchmark outputs/benchmark --benchmark-fixtures fixtures.json
\`\`\`

The benchmark manifest maps each character to its three views. Relative image paths are resolved against the manifest's directory:

\`\`\`json
{
  "character": {
    "front": "front.png",
    "three_quarter_left": "left.png",
    "three_quarter_right": "right.png"
  }
}
\`\`\`

It places X, open (D), sad and happy mouths. Every gate except \`framing\` counts as an engine gate; \`framing\` diagnoses the source plate.

## Design rules

- Deterministic: the same inputs produce the same result, without paid API calls.
- No per-character constants: geometry, colors and line weight are measured from each plate. The same rules apply to every character; only the view changes proportions.
- The mouth is centered on the face axis in the free mouth space between the nose and chin, including an opening in a beard. Width is a fixed fraction of face width per view.
- Occluders stay above the mouth: an overhanging mustache is restored on top of the mouth.
- No seams: mouths are drawn on transparent sprites and composited with premultiplied anti-aliased alpha, preserving surrounding skin texture without rectangular patches or blurred areas.

## Gates

Placement gates (\`mouth_place.evaluate_gates\`):

| Gate | Pass condition |
| --- | --- |
| \`seam_detect\` | No straight luminance step of 12.0 Lab or more across skin spanning 0.18 of the face unit |
| \`blur_patch\` | Mouth-skin Laplacian variance / cheek-skin variance >= 0.42 |
| \`double_mouth\` | At most 1 distinct mouth band |
| \`mouth_centered\` | Distance from face axis / face width <= 0.03 |
| \`mouth_width_ratio\` | Mouth width / face width within +/- 0.06 of 0.35 (front), 0.30 (three-quarter) or 0.20 (profile); pursed mouths within +/- 0.08 of 0.22 (front) or 0.19 (three-quarter) |
| \`patch_box_detect\` | Perimeter-to-cheek edge energy <= 2.05, and no hard alpha edge on the sprite border |
| \`occluder_order\` | Mustache color difference from the original <= 6.0 Lab |
| \`texture_continuity\` | Increase in directional texture anisotropy <= 0.38; beard continuity around an opening >= 0.80 |
| \`framing\` | Source head clipped by 0 image edges |

Pack gates (\`gates_v2.evaluate_pack\`) include all official gates from \`products/animind_core/matrix/gates.py\`, whose thresholds are in \`LIMITS\`, plus:

| Gate | Pass condition |
| --- | --- |
| \`brow_ghost\` | With brows raised, at most 5% of the exposed resting-brow area is darker by more than 12 Lab, and the 90th-percentile darkening <= 12 Lab |
| \`eye_fidelity\` | Open eyes differ from the original by mean Lab delta-E <= 3.0; sclera brightness <= original + 1.5 L* |
| \`mouth_halo\` | Mouth-pocket skin differs from surrounding skin by <= 8.0 Lab; green-halo fraction <= 0.35 for mustache/beard faces |
| \`double_mouth\` | At most 1 mouth line |
| \`anchors\` | Mouth lies between 0.54 and 0.80 of the eye-to-chin distance; offset from mouth center <= 0.03 of face width; viseme movement <= 0.02 of face height (MouthSpace fallback) |
| \`mouth_anchor\` | Distance from the expected mouth position <= 0.03 of the reference width |

The mouth and anchor overrides apply only to mustache/beard faces (or when the mustache hides the nose or chin); other faces use the unchanged official checks.

## Tests

\`\`\`bash
pytest -q tests/test_animind_engine_v2.py
\`\`\`

The tests generate synthetic plates in memory and need no image fixtures.
