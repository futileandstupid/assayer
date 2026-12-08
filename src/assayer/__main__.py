"""Console script entrypoint delegating process arguments and standard streams to gateway CLI."""

import sys

from pydantic import validate_call

from assayer.domain import CALL_CONFIG
from assayer.gateway import run_assayer_cli


@validate_call(config=CALL_CONFIG, validate_return=True)
def main() -> int:
    """Execute Assayer CLI against sys.argv[1:] and standard streams."""
    return run_assayer_cli(tuple(sys.argv[1:]), stdout=sys.stdout, stderr=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
