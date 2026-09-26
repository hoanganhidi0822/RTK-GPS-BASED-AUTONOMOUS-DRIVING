#!/usr/bin/env python3
"""Build (and validate) a lane-level HD map from recorded GNSS traces.

Usage::

    python tools/build_map.py data/maps/hcmute_campus/build_spec.yaml [--out DIR]

Writes ``map.yaml``, ``lanes/*.csv`` and ``validation_report.md`` next to the spec (or into
``--out``). Exit code 1 if the validation reports errors.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rtkad.mapping.builder import build_map, render_report
from rtkad.mapping.validation import has_errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="output directory")
    args = parser.parse_args()
    out = args.out or args.spec.parent
    result = build_map(args.spec, out)
    report = render_report(result)
    (out / "validation_report.md").write_text(report, encoding="utf-8")
    for issue in result.issues:
        print(issue)
    print(f"wrote {result.map_file} ({len(result.lanes)} lanes)")
    return 1 if has_errors(result.issues) else 0


if __name__ == "__main__":
    raise SystemExit(main())
