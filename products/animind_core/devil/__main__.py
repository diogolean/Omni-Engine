"""Build and score the devil pack. ``python -m products.animind_core.devil PLATES OUT``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .build import build_pack
from .review import write_review


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the devil animind.matrix.v1 pack")
    parser.add_argument("plates", type=Path, help="folder with devil_front.jpg, devil_34left.jpg, devil_34right.jpg")
    parser.add_argument("out", type=Path, help="pack folder, outside git")
    parser.add_argument("--review", type=Path, help="review artifacts folder")
    args = parser.parse_args(argv)
    build_pack(args.plates, args.out)
    review = args.review or (args.out / "_review")
    report = write_review(args.out, review)
    json.dump({key: report[key] for key in ("name", "ready", "sharedReady", "failedGates")}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0 if report.get("ready") else 1


if __name__ == "__main__":
    raise SystemExit(main())
