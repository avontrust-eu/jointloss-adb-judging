"""QuantAssess solver for the public qjlb JSON request/response contract.

Standard library only on the DRB path: it deliberately imports neither numpy nor
the official ``qjlb`` package at runtime. ``qjlb.model`` pulls in scipy.stats and
``quantassess.general_config`` pulls in scipy.linalg; together those cost more than
the entire computation (0.15 s of numpy, 0.50 s with scipy.linalg, on the reference
pod, against ~4 ms of arithmetic). numpy is imported lazily for the World Bank ELT
path, which reads 420k-row catalogues. The official package is still used by the
test suite and by the parity/head-to-head runs.

Arguments are parsed by hand rather than with argparse for the same reason:
argparse alone costs ~9 ms of every fresh process the harness spawns.
"""

import json
import sys
from pathlib import Path

from quantassess.official_benchmark import solve_request


def _fail(message):
    sys.stderr.write(f"{message}\n")
    raise SystemExit(2)


def main():
    argv = sys.argv[1:]
    request_path = None
    output_path = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--request", "--output") and i + 1 < len(argv):
            if arg == "--request":
                request_path = argv[i + 1]
            else:
                output_path = argv[i + 1]
            i += 2
        else:
            _fail(f"unrecognised argument: {arg}")

    if request_path is None or output_path is None:
        _fail("usage: team_solver.py --request REQUEST --output OUTPUT")

    try:
        request = json.loads(Path(request_path).read_text(encoding="utf-8"))
        response = solve_request(request, Path.cwd())
    except (OSError, ValueError) as error:
        _fail(str(error))

    Path(output_path).write_text(
        json.dumps(response, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
