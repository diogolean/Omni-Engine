"""``python -m products.animind_core.import_aiwake deepseek_cyborg_v3 --source DIR --dest DIR``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .backgrounds import import_backgrounds
from .catalog import BACKGROUNDS, PUPPETS
from .importer import import_puppet
from .robot import score as score_robot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import an Aiwake puppet into animind.matrix.v1")
    parser.add_argument("aiwake_id", nargs="?", help="Aiwake character id")
    parser.add_argument("--source", type=Path, help="Aiwake puppets folder")
    parser.add_argument("--dest", type=Path, help="CORE pack folder")
    parser.add_argument("--backgrounds", type=Path, help="write imported arenas here")
    parser.add_argument("--inventory", action="store_true", help="print the known puppets and arenas")
    parser.add_argument("--score", action="store_true", help="score the imported pack with the robot_capsule profile")
    args = parser.parse_args(argv)
    if args.inventory:
        json.dump({"puppets": PUPPETS, "backgrounds": BACKGROUNDS}, __import__("sys").stdout, indent=2)
        __import__("sys").stdout.write("\n")
        return 0
    if args.backgrounds:
        if args.source is None:
            parser.error("--backgrounds needs --source")
        json.dump(import_backgrounds(args.source, args.backgrounds), __import__("sys").stdout, indent=2)
        __import__("sys").stdout.write("\n")
        return 0
    if not args.aiwake_id:
        parser.error("aiwake_id is required")
    path = import_puppet(args.aiwake_id, source=args.source, dest=args.dest)
    if args.score:
        record = score_robot(path)
        print(json.dumps({"path": str(path), "ready": record["ready"], "failedGates": record["failedGates"]}, indent=2))
        return 0 if record["ready"] else 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
