# This file is part of the DiscoPoP software (http://www.discopop.tu-darmstadt.de)
#
# Copyright (c) 2020, Technische Universitaet Darmstadt, Germany
#
# This software may be modified and distributed under the terms of
# the 3-Clause BSD License.  See the LICENSE file in the package base
# directory for details.

"""Compiles and runs calibration_bench."""

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

_TIMEOUT = 60  # seconds per command. All of them together usually take 1 to 2 seconds

# source file -> optimization level, as in CMakeLists.txt: the work of the tests is removed if they are optimized
_SOURCES = {"calibration_bench.cc": "-O2", "doall_tests.cc": "-O0", "reduction_tests.cc": "-O0"}


class CalibrationError(Exception):
    """The benchmark could not be compiled or run. The message names the reason."""


@dataclass(frozen=True)
class CalibrationResult:
    threads: int
    doall_delay_us: float  # time to start and end a parallel loop in micro seconds
    reduction_delay_us: float  # the same for a loop with a reduction
    speedup: float  # of a compute-bound loop, i.e. an upper bound
    compiler: str


def find_compiler() -> str:
    """$CXX unless it is one of the instrumenting wrappers of DiscoPoP, otherwise clang++ or the newest clang++-<N>.
    There is no fallback to g++: its OpenMP runtime has other delays, so it has to be chosen explicitly."""
    compiler = os.environ.get("CXX", "").strip()
    if compiler:
        name = os.path.basename(shlex.split(compiler)[0])
        if not name.startswith("discopop_") and not name.endswith("_wrapper.sh"):
            return compiler
    if shutil.which("clang++"):
        return "clang++"
    versions = set()
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if os.path.isdir(directory):
            matches = (re.fullmatch(r"clang\+\+-(\d+)", name) for name in os.listdir(directory))
            versions |= {int(match[1]) for match in matches if match}
    for version in sorted(versions, reverse=True):
        if shutil.which(f"clang++-{version}"):
            return f"clang++-{version}"
    raise CalibrationError("no clang++ found, set CXX to the compiler to be used")


def calibrate(threads: int | None = None, compiler: str | None = None) -> CalibrationResult:
    """Measures this machine. threads: default of the OpenMP runtime if None (OMP_NUM_THREADS or all CPUs).
    compiler: the one of the program to be parallelized, may contain options; see find_compiler if None.
    Raises CalibrationError."""
    compiler = compiler or find_compiler()
    command = shlex.split(compiler)
    sources = _get_source_directory()
    with tempfile.TemporaryDirectory(prefix="discopop_openmp_microbench_") as directory:
        objects = []
        for source, optimization in _SOURCES.items():
            objects.append(os.path.join(directory, source + ".o"))
            options = [optimization, "-std=c++14", "-fopenmp", "-DARRAY_SIZE=1"]
            _run(command + options + ["-c", str(sources / source), "-o", objects[-1]])
        program = os.path.join(directory, "calibration_bench")
        _run(command + ["-fopenmp"] + objects + ["-o", program])
        output = _run([program] + (["-T", str(threads)] if threads is not None else []))
    try:
        values = json.loads(output)
        result = CalibrationResult(
            int(values["threads"]),
            float(values["doall_delay_us"]),
            float(values["reduction_delay_us"]),
            float(values["speedup"]),
            compiler,
        )
    except (ValueError, KeyError, TypeError) as error:
        raise CalibrationError("unexpected output of the benchmark: " + output) from error
    return result


def _get_source_directory() -> Path:
    """The sources are part of the installed package. In a checkout, they are next to it."""
    packaged = Path(__file__).parent / "sources"
    return packaged if packaged.is_dir() else Path(__file__).parent.parent


def _run(command: list[str]) -> str:
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CalibrationError(str(error)) from error
    if result.returncode != 0:
        raise CalibrationError(
            f"exit code {result.returncode} of: {shlex.join(command)}\n{(result.stderr or result.stdout).strip()}"
        )
    return result.stdout
