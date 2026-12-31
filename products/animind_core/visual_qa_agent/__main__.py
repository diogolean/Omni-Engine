"""python -m products.animind_core.visual_qa_agent observe MP4 --trace frames.json --out DIR"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .observe import observe_video


def main() -> None:
    parser = argparse.ArgumentParser(prog="visual_qa_agent")
    parser.add_argument("command", choices=["observe"])
    parser.add_argument("mp4", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--skin", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-judge", action="store_true")
    args = parser.parse_args()
    report = observe_video(
        args.mp4, args.out, trace_path=args.trace, reference=args.reference, skin=args.skin, judge=not args.no_judge,
    )
    print(json.dumps({
        "block": report["block"],
        "approve": report["approve"],
        "provider": (report.get("vision") or {}).get("provider"),
        "scores": (report.get("vision") or {}).get("scores"),
        "sheet": report["sheet"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
