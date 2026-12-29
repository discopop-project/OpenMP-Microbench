# This file is part of the DiscoPoP software (http://www.discopop.tu-darmstadt.de)
#
# Copyright (c) 2020, Technische Universitaet Darmstadt, Germany
#
# This software may be modified and distributed under the terms of
# the 3-Clause BSD License.  See the LICENSE file in the package base
# directory for details.

import json
import sys
from argparse import ArgumentParser
from dataclasses import asdict

from discopop_openmp_microbench.calibration import CalibrationError, calibrate


def main() -> None:
    parser = ArgumentParser(
        description="Measure the start-up delays of parallel loops and the speedup of this machine."
    )
    parser.add_argument("-T", "--threads", type=int, help="default: OMP_NUM_THREADS or all CPUs")
    parser.add_argument("-O", "--output", help="JSON file for the results (default: stdout)")
    parser.add_argument(
        "--compiler",
        help="the compiler of the program to be parallelized, as the results depend on its OpenMP runtime "
        "(default: $CXX, otherwise clang++ or the newest clang++-<N>)",
    )
    arguments = parser.parse_args()
    try:
        result = json.dumps(asdict(calibrate(arguments.threads, arguments.compiler)), indent=2)
    except CalibrationError as error:
        sys.exit("Calibration failed: " + str(error))
    if arguments.output is None:
        print(result)
    else:
        with open(arguments.output, "w") as f:
            f.write(result + "\n")


if __name__ == "__main__":
    main()
