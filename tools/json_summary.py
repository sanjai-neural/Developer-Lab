"""Validate JSON and report its root structure."""
import argparse
import json
import sys
from pathlib import Path


def summarize(value):
    if isinstance(value, dict):
        return {"type": "object", "count": len(value)}
    if isinstance(value, list):
        return {"type": "array", "count": len(value)}
    return {"type": type(value).__name__, "count": 1}


def reject_nonstandard_constant(token):
    raise ValueError(f"Non-standard JSON constant: {token}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.path.open(encoding="utf-8") as stream:
            data = json.load(stream, parse_constant=reject_nonstandard_constant)
    except (OSError, UnicodeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(summarize(data), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
