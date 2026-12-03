"""Run a long command while keeping a Windows laptop awake.

Windows laptops with Modern Standby enter standby as soon as the display turns off, and a
benchmark measured across standby is invalid (the wall clock keeps running while the process is
frozen). This wrapper asks Windows to keep both the system and the display on for as long as the
command runs, through ``SetThreadExecutionState``; the request ends when the command exits and no
power setting is changed. A closed lid or a manual sleep still sleeps the laptop. On other
operating systems the command simply runs.

Usage (from the repository folder, in its own PowerShell window; everything after ``--`` is
the command to run)::

    .venv\\Scripts\\python scripts\\keep_awake.py --log outputs\\bench.txt -- `
        .venv\\Scripts\\gizirag.exe benchmark --device cpu --repeats 3 --tag cpu
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002


def _set_state(flags: int) -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(flags)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", default=None, help="file that receives the command's output")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="command after --")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("give the command to run after --")

    _set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
    start = time.time()
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "keeping system and display awake", flush=True)
    try:
        if args.log:
            with open(args.log, "w", encoding="utf-8") as log:
                code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT)
        else:
            code = subprocess.call(command)
    finally:
        _set_state(ES_CONTINUOUS)
    print(
        time.strftime("%Y-%m-%d %H:%M:%S"),
        f"finished with exit code {code} after {(time.time() - start) / 3600:.2f} h",
        flush=True,
    )
    return code


if __name__ == "__main__":
    sys.exit(main())
