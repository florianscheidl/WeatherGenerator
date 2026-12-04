#!/usr/bin/env python3
"""
Sync the virtual environment with `uv sync`, in the uv link mode of the platform.

The link mode is taken from, in order of precedence:
1. a --link-mode argument,
2. UV_LINK_MODE in the environment,
3. a --platform-link-mode argument, which scripts/actions.sh sync fills with uv_link_mode
   from the platform's paths.yml in WeatherGenerator-private,
4. uv's own configuration, i.e. link-mode in pyproject.toml.

In hardlink mode, packages that the venv holds as symlinks are reinstalled as hardlinks.

All other arguments are passed through to uv sync.
"""

import argparse
import logging
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
# Above this many packages, relinking is slower than syncing into a fresh venv.
MANY_PACKAGES = 50

HARDLINK = "hardlink"


def default_link_mode() -> str:
    """Link mode that uv resolves from its configuration (pyproject.toml)."""
    # --show-settings prints the resolved settings and exits without syncing. It is a hidden
    # option with an unstable format, which is fine as pyproject.toml pins the uv version.
    settings = subprocess.run(
        ["uv", "sync", "--show-settings"], cwd=REPO_ROOT, stdout=subprocess.PIPE, text=True
    ).stdout
    match = re.search(r"^\s*link_mode: (\w+),$", settings, re.MULTILINE)
    if match is None:
        raise RuntimeError("Could not read the link mode from `uv sync --show-settings`.")
    return match.group(1).lower()


def symlinked_packages() -> list[str]:
    """Names of the venv packages installed as symlinks."""
    return [
        # <name>-<version>.dist-info: the name itself contains no "-", they are escaped as "_".
        metadata.parent.name.split("-", 1)[0]
        for metadata in sorted(
            REPO_ROOT.glob(".venv/lib/python3*/site-packages/*.dist-info/METADATA")
        )
        if metadata.is_symlink()
    ]


def main(link_mode: str, uv_args: list[str]) -> int:
    # Only symlinks are replaced. In the other modes uv keeps the installed packages as they
    # are and uses the link mode just for packages it adds or updates.
    packages = symlinked_packages() if link_mode == HARDLINK else []
    if packages:
        logger.info(f"Relinking {len(packages)} symlinked packages as {link_mode}")
    if len(packages) > MANY_PACKAGES:
        logger.info(
            "On a shared filesystem this can take half an hour. Faster: interrupt "
            "(Ctrl-C), move the venv aside (mv .venv .venv.old) and sync again."
        )
    relink = [f"--reinstall-package={package}" for package in packages]

    # Use the cpu extra only on mac
    extra = "cpu" if platform.system() == "Darwin" else "gpu"
    command = ["uv", "sync", "--all-packages", "--extra", extra, *relink, *uv_args]
    env = os.environ | {"UV_LINK_MODE": link_mode}
    return subprocess.run(command, cwd=REPO_ROOT, env=env).returncode


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # No abbreviations: they could capture options meant for uv sync.
    parser = argparse.ArgumentParser(
        description="Sync the venv. Other arguments are passed to uv sync.", allow_abbrev=False
    )
    parser.add_argument("--link-mode", help="uv link mode, overrides all other settings")
    parser.add_argument(
        "--platform-link-mode", help="uv link mode if neither --link-mode nor UV_LINK_MODE is set"
    )
    args, uv_args = parser.parse_known_args()

    candidates = {
        "--link-mode": args.link_mode,
        "UV_LINK_MODE": os.environ.get("UV_LINK_MODE"),
        "platform config": args.platform_link_mode,
    }
    source, link_mode = next(
        ((source, mode) for source, mode in candidates.items() if mode), ("pyproject.toml", None)
    )
    link_mode = link_mode or default_link_mode()
    logger.info(f"uv link mode: {link_mode} (from {source})")

    sys.exit(main(link_mode, uv_args))
