# animindly-visual-qa

Observe-mode visual QA for Animindly puppets. Scores block. They never approve. Diogo approves by looking.

## Run

```bash
python -m products.animind_core.visual_qa_agent observe VIDEO.mp4 \
  --trace frames.json \
  --reference /workspace/animindly/assets/validated-puppets/albert_einstein/views/front/head.png \
  --out /tmp/visual-qa
```

## Rules

- Reuse `qa.py`, `frameqa.py`, and the seam, blur, tone-block and double-mouth checks. Do not build a new face engine.
- Crops are mouth, brows, neck, edges and the turn, at 2x and 4x, beside the approved Einstein reference.
- Items, each 0 to 10: mouth position, eyebrows, stable head while speaking, turn to camera, no floating parts, cel-shading. Any item below 8 blocks.
- Vision order: Grok 4.7, then DeepSeek Flash (`deepseek-flash`). `deepseek-v4-pro` cannot see images.
- If no vision model answers, the check fails. Never approve from text alone.
- Observe mode does not re-render and does not merge.
