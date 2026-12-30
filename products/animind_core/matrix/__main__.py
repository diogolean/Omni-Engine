"""Score a puppet folder against the matrix. ``python -m products.animind_core.matrix FOLDER``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import contract


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score a puppet against animind.matrix.v1")
    parser.add_argument("folder", nargs="?", help="puppet folder")
    parser.add_argument("--schema", action="store_true", help="print the contract as JSON")
    args = parser.parse_args(argv)
    if args.schema or not args.folder:
        json.dump(contract.document(), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    from . import gates, pack

    found = pack.load(Path(args.folder))
    checks = gates.run(found)
    failed = [check.to_dict() for check in checks if not check.passed]
    json.dump({"name": found.name, "passed": not failed, "failed": failed, "checks": len(checks)}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
