# This file is part of the DiscoPoP software (http://www.discopop.tu-darmstadt.de)
#
# Copyright (c) 2020, Technische Universitaet Darmstadt, Germany
#
# This software may be modified and distributed under the terms of
# the 3-Clause BSD License.  See the LICENSE file in the package base
# directory for details.
"""The release plan of the workflow "Release": publish the package if its VERSION is not on PyPI yet.

``check`` (offline, part of the CI) fails if VERSION is no valid version (PEP 440). ``plan`` queries PyPI as well and
writes ``version`` and ``publish`` (``true|false``) to ``$GITHUB_OUTPUT`` in GitHub Actions.

Usage: ``python3 scripts/release.py check|plan``. Needs ``packaging``.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

from packaging.version import InvalidVersion, Version

PYPI_URL = "https://pypi.org/pypi/discopop-openmp-microbench/json"
VERSION_FILE = Path(__file__).resolve().parents[1] / "VERSION"


def published_versions() -> list[str]:
    """The versions on PyPI (yanked ones included: PyPI never accepts a version twice)."""
    try:
        with urllib.request.urlopen(PYPI_URL, timeout=30) as response:
            return list(json.load(response)["releases"])
    except urllib.error.HTTPError as error:
        if error.code == 404:  # never published
            return []
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the version or plan the release.")
    parser.add_argument("command", choices=("check", "plan"))
    command = parser.parse_args().command
    text = VERSION_FILE.read_text().strip()
    try:
        version = Version(text)
    except InvalidVersion:
        sys.exit(f"VERSION: {text!r} is no valid version (PEP 440)")
    if command == "check":
        print(f"VERSION {version} is valid.")
        return
    publish = version not in [Version(published) for published in published_versions()]
    print(f"{version}: " + ("publish" if publish else "already on PyPI"))
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"version={text}\npublish={'true' if publish else 'false'}\n")


if __name__ == "__main__":
    main()
