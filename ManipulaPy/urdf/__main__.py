# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check an expanded URDF from the shell or a CI job."""

import argparse
import json
import sys
from pathlib import Path

from .parser import URDFParser


def main(argv=None) -> int:
    """Return 0 for success, 1 for failed checks and 2 for invalid input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="expanded URDF file")
    parser.add_argument("--expected-mass", type=float, metavar="KG")
    parser.add_argument(
        "--mass-tolerance",
        type=float,
        default=0.1,
        metavar="FRACTION",
        help="relative tolerance for the total mass (default 0.1)",
    )
    parser.add_argument(
        "--skip-meshes", action="store_true", help="skip mesh file checks"
    )
    parser.add_argument(
        "--check-model",
        action="store_true",
        help="also compare the computed kinematics and dynamics with the URDF",
    )
    parser.add_argument(
        "--fail-on-warning", action="store_true", help="also fail on warnings"
    )
    parser.add_argument("--json", action="store_true", help="write JSON to stdout")
    args = parser.parse_args(argv)
    try:
        robot = URDFParser.parse_file(args.file, expanded_only=True)
        report = robot.validate_physics(
            expected_mass=args.expected_mass,
            mass_tolerance=args.mass_tolerance,
            check_meshes=not args.skip_meshes,
            check_model=args.check_model,
        )
    except (OSError, ValueError) as exc:
        if args.json:
            print(json.dumps({"valid": False, "error": str(exc)}))
        else:
            print(f"{args.file}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report.to_dict(), allow_nan=False) if args.json else report)
    if not report.valid or (args.fail_on_warning and report.warnings):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
