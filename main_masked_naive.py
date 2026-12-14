#!/usr/bin/env python3
"""Entry point for masked-positive PU training."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ["PU_MASKED_ENTRY"] = "1"

TARGET_MODIFICATIONS = ("m6A", "m5C", "A_to_I")


def _requested_target_mod(argv=None) -> str:
    values = list(sys.argv[1:] if argv is None else argv)
    result = "all"
    index = 0
    while index < len(values):
        token = values[index]
        if token == "--target_mod":
            if index + 1 >= len(values):
                raise ValueError("--target_mod is missing its value")
            result = values[index + 1]
            index += 2
            continue
        if token.startswith("--target_mod="):
            result = token.split("=", 1)[1]
        index += 1
    return result


def build_all_mod_subprocess_commands(argv=None):
    """Remove parent target-mod options and append one canonical child value."""
    parent_args = list(sys.argv[1:] if argv is None else argv)
    inherited_args = []
    index = 0
    while index < len(parent_args):
        token = parent_args[index]
        if token == "--target_mod":
            if index + 1 >= len(parent_args):
                raise ValueError("--target_mod is missing its value")
            index += 2
            continue
        if token.startswith("--target_mod="):
            index += 1
            continue
        inherited_args.append(token)
        index += 1
    entrypoint = str(Path(__file__).resolve())
    return [
        [sys.executable, entrypoint, *inherited_args, "--target_mod", target_mod]
        for target_mod in TARGET_MODIFICATIONS
    ]


def run_all_modifications(argv=None) -> None:
    for target_mod, command in zip(
        TARGET_MODIFICATIONS, build_all_mod_subprocess_commands(argv)
    ):
        print(f"[ALL-MODS START] {target_mod}", flush=True)
        subprocess.run(command, check=True)
        print(f"[ALL-MODS COMPLETE] {target_mod}", flush=True)
    print("[ALL THREE MODIFICATIONS COMPLETE]", flush=True)


def main() -> None:
    # Let the shared parser render help without accidentally dispatching jobs.
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        import main as project_main
        project_main.main()
        return
    target_mod = _requested_target_mod()
    if target_mod == "all":
        run_all_modifications()
        return
    if target_mod not in TARGET_MODIFICATIONS:
        raise ValueError(
            "--target_mod must be one of all, m6A, m5C, A_to_I"
        )
    import main as project_main
    project_main.main()


if __name__ == "__main__":
    main()
