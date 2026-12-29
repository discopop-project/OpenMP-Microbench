# This file is part of the DiscoPoP software (http://www.discopop.tu-darmstadt.de)
#
# Copyright (c) 2020, Technische Universitaet Darmstadt, Germany
#
# This software may be modified and distributed under the terms of
# the 3-Clause BSD License.  See the LICENSE file in the package base
# directory for details.

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from discopop_openmp_microbench import CalibrationError, calibrate, find_compiler


def _add_program(directory: Path, name: str, script: str = "") -> None:
    directory.mkdir(exist_ok=True)
    (directory / name).write_text("#!/bin/sh\n" + script)
    (directory / name).chmod(0o755)


@pytest.fixture
def path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The only directory with compilers."""
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.delenv("CXX", raising=False)
    _add_program(tmp_path / "bin", "g++")
    return tmp_path / "bin"


def test_the_newest_clang_is_used(path: Path) -> None:
    for name in ("clang++-9", "clang++-19", "clang++-tool-99"):
        _add_program(path, name)
    assert find_compiler() == "clang++-19"
    _add_program(path, "clang++")
    assert find_compiler() == "clang++"


def test_cxx_is_used_unless_it_is_a_wrapper_of_discopop(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _add_program(path, "clang++")
    monkeypatch.setenv("CXX", "g++ -march=native")
    assert find_compiler() == "g++ -march=native"
    for wrapper in ("discopop_cxx", "/some/where/CXX_wrapper.sh"):
        monkeypatch.setenv("CXX", wrapper)
        assert find_compiler() == "clang++"


def test_gcc_is_no_silent_fallback(path: Path) -> None:
    with pytest.raises(CalibrationError, match="set CXX"):
        calibrate()


@pytest.mark.parametrize(
    "script, message",
    [("echo no OpenMP >&2; exit 1", "no OpenMP"), ("exit 0", "calibration_bench")],
    ids=["failing compiler", "no program created"],
)
def test_errors_are_reported(path: Path, script: str, message: str) -> None:
    _add_program(path, "clang++", script)
    with pytest.raises(CalibrationError, match=message):
        calibrate()


@pytest.fixture
def compiler() -> str:
    try:
        return find_compiler()
    except CalibrationError as error:
        pytest.skip(str(error))


@pytest.mark.parametrize("gcc", [False, True], ids=["default compiler", "g++"])
def test_the_machine_is_measured(compiler: str, tmp_path: Path, gcc: bool) -> None:
    """Only the plausibility: the values depend on the machine."""
    if gcc:
        compiler = "g++"
        if shutil.which(compiler) is None:
            pytest.skip("g++ is not installed")
    threads = min(2, os.cpu_count() or 1)
    output = tmp_path / "result.json"
    command = [sys.executable, "-m", "discopop_openmp_microbench", "-T", str(threads), "-O", str(output)]
    subprocess.run(command + ["--compiler", compiler], check=True)

    result = json.loads(output.read_text())
    assert (result["threads"], result["compiler"]) == (threads, compiler)
    assert 0 < result["doall_delay_us"] < 10000 and 0 < result["reduction_delay_us"] < 10000
    # below 1 if the compiler optimizes the sequential loop more than the parallel one, as GCC 13 did
    assert 0.6 * threads < result["speedup"] < 1.4 * threads


def test_a_missing_openmp_support_is_reported(compiler: str) -> None:
    with pytest.raises(CalibrationError, match="has to be compiled with OpenMP support"):
        calibrate(compiler=compiler + " -U_OPENMP")
