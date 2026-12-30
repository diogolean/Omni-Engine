"""Score a puppet folder against the matrix. ``python -m products.animind_core.matrix FOLDER``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import charge, contract, generate, settle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score a puppet against animind.matrix.v1")
    parser.add_argument("folder", nargs="?", help="puppet folder")
    parser.add_argument("--schema", action="store_true", help="print the contract as JSON")
    parser.add_argument("--out", type=Path, help="write matrix.json and the contact sheet here")
    parser.add_argument("--repair", action="store_true", help="repair offline before scoring")
    parser.add_argument("--eyes-track", choices=("true", "false"), help="override eye tracking")
    parser.add_argument("--charge-heads", type=Path, help="approved charge head folder")
    parser.add_argument("--p82", type=Path, help="p82 front sprite folder")
    parser.add_argument("--generate-mouths", action="store_true", help="plan or generate matrix mouth sheets")
    parser.add_argument("--dry-run", action="store_true", help="with --generate-mouths, print image count and cost only")
    parser.add_argument("--reference", type=Path, help="original pack whose jaw contour the score compares")
    parser.add_argument("--place", action="store_true", help="seat each existing mouth on the nose-chin anchor")
    parser.add_argument("--mouth-scale", type=float, default=1.0, help="uniform mouth scale, 0.7 to 1.3")
    parser.add_argument("--mouth-offset", default="0,0", help="mouth offset dx,dy as a percent of face width")
    parser.add_argument("--view", help="view that receives the scale and offset; other views stay at 1.0 and 0")
    args = parser.parse_args(argv)
    if args.schema or (not args.folder and not args.charge_heads):
        json.dump(contract.document(), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    track = None if args.eyes_track is None else args.eyes_track == "true"
    if args.generate_mouths:
        if not args.folder:
            parser.error("--generate-mouths needs a puppet folder")
        if args.dry_run:
            generate.dry_run(Path(args.folder))
            return 0
        if args.out is None:
            parser.error("paid generation needs --out, a new folder outside the source pack")
        generate.generate(Path(args.folder), args.out)
        return 0
    if args.charge_heads:
        if not args.p82 or not args.out:
            parser.error("--charge-heads needs --p82 and --out")
        charge.rebuild(args.charge_heads, args.p82, args.out)
        record = settle.settle(args.out, args.out, do_repair=False)
        record["paidNeeds"] = charge.paid_needs()
        (args.out / "matrix.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    else:
        place = args.repair or args.place or args.mouth_scale != 1.0 or args.mouth_offset != "0,0"
        if place and args.out is None:
            parser.error("--place needs --out, a new folder outside the source pack")
        try:
            dx, dy = (float(part) for part in args.mouth_offset.split(","))
        except ValueError:
            parser.error("--mouth-offset is dx,dy, a percent of face width")
        tune = None
        if args.mouth_scale != 1.0 or (dx, dy) != (0.0, 0.0):
            row = {"scale": args.mouth_scale, "offset": [dx, dy]}
            if args.view:
                tune = {contract.pack_view(args.view): row}
            else:
                tune = {name: row for name in contract.REQUIRED_VIEWS}
        record = settle.settle(
            Path(args.folder), args.out, do_repair=place, eyes_track=track, reference=args.reference, tune=tune,
        )
    json.dump({key: record[key] for key in ("name", "ready", "failedGates", "repairs") if key in record}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0 if record.get("ready") else 1


if __name__ == "__main__":
    raise SystemExit(main())
