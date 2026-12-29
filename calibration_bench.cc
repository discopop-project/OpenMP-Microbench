/*
 * This file is part of the DiscoPoP software
 * (http://www.discopop.tu-darmstadt.de)
 *
 * Copyright (c) 2020, Technische Universitaet Darmstadt, Germany
 *
 * This software may be modified and distributed under the terms of
 * the 3-Clause BSD License.  See the LICENSE file in the package base
 * directory for details.
 *
 */

// Quick calibration: the time to start a parallel loop, with and without a reduction, and the speedup of a compute-bound
// loop, with fixed parameters. It takes about a second. The delays are measured with the tests DOALL and FOR (reduction).
//
// Neither omp.h nor commons.cc is used, so that it compiles fast and without the OpenMP development files.
#ifndef _OPENMP
#error "calibration_bench has to be compiled with OpenMP support, e.g. -fopenmp"
#endif

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

#include "doall_bench.h"
#include "reduction_bench.h"

typedef void (&Test)(const DataPoint&);

const char *USAGE = "Usage: calibration_bench [-T <threads>] [-O <file>]\n"
                    "  -T  number of threads (default: the one of the OpenMP runtime, i.e. OMP_NUM_THREADS or all CPUs)\n"
                    "  -O  JSON file for the results (default: stdout)\n";

/// @brief The time of a single directive in us
double Time(Test test, const DataPoint &data) {
    auto before = std::chrono::steady_clock::now();
    test(data);
    std::chrono::duration<double, std::micro> time = std::chrono::steady_clock::now() - before;
    return time.count() / data.directive;
}

double Median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

/// @brief The overhead T_parallel - T_seq / N_threads of a loop with one tiny iteration per thread. The loops follow
/// each other without serial code in between: the delay matters most for loops which are entered often.
double MeasureDelay(Test test, Test reference, unsigned int threads) {
    DataPoint data{};
    data.threads = threads;
    data.iterations = threads;
    data.workload = 1;
    data.directive = 100;

    std::vector<double> delays;
    for (int repetition = 0; repetition < 100; repetition++) {
        double reference_time = Time(reference, data);
        delays.push_back(Time(test, data) - reference_time / threads);
    }
    return Median(delays);
}

/// @brief Optimized, compute-bound work. The existing tests are compiled without optimizations, and the cores of hybrid
/// CPUs differ more for such code than for the one of real programs, which lowers the speedup.
/// Not inlined, so that the sequential and the parallel loop run the same code: GCC 13 vectorizes only the former.
__attribute__((noinline)) static double Compute(double value, long steps) {
    for (long i = 0; i < steps; i++) {
        value = value * 1.0000001 + 0.5;
    }
    return value;
}

/// @brief T_seq / T_parallel of a compute-bound loop with the default schedule. Every thread is busy for several ms, so
/// that the time to start the loop is negligible.
double MeasureSpeedup(int threads) {
    const int iterations = 100 * threads;
    const long steps = 40000;
    std::vector<double> results(iterations);

    // the fastest repetitions, as other processes only add time and a single one is enough to disturb the parallel loop
    double sequential = std::numeric_limits<double>::max(), parallel = sequential;
    for (int repetition = 0; repetition < 5; repetition++) {
        auto before = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; i++) {
            results[i] = Compute(i, steps);
        }
        auto between = std::chrono::steady_clock::now();
        #pragma omp parallel for num_threads(threads)
        for (int i = 0; i < iterations; i++) {
            results[i] = Compute(i, steps);
        }
        auto after = std::chrono::steady_clock::now();
        sequential = std::min(sequential, std::chrono::duration<double>(between - before).count());
        parallel = std::min(parallel, std::chrono::duration<double>(after - between).count());
    }
    volatile double used = results[iterations / 2]; // keeps the compiler from removing the work
    (void) used;
    return sequential / parallel;
}

int main(int argc, char **argv) {
    int threads = 0;
    const char *file_name = nullptr;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 < argc && std::strcmp(argv[i], "-T") == 0 && std::atoi(argv[i + 1]) > 0) {
            threads = std::atoi(argv[i + 1]);
        } else if (i + 1 < argc && std::strcmp(argv[i], "-O") == 0) {
            file_name = argv[i + 1];
        } else {
            std::cerr << USAGE;
            return 1;
        }
    }

    // The first parallel region creates the threads, which is not part of the measurements
    int actual_threads = 0;
    if (threads > 0) {
        #pragma omp parallel num_threads(threads) reduction(+ : actual_threads)
        actual_threads += 1;
        if (actual_threads != threads) {
            std::cerr << "Requested " << threads << " threads, but got " << actual_threads << std::endl;
            return 1;
        }
    } else {
        #pragma omp parallel reduction(+ : actual_threads)
        actual_threads += 1;
    }

    double doall_delay = MeasureDelay(TestDoAll, ReferenceWithoutArray, actual_threads);
    double reduction_delay = MeasureDelay(ReductionFor, Reference, actual_threads);
    double speedup = MeasureSpeedup(actual_threads);

    std::ofstream file;
    if (file_name != nullptr) {
        file.open(file_name);
    }
    std::ostream &output = file_name != nullptr ? file : std::cout;
    output << "{\n"
           << "  \"threads\": " << actual_threads << ",\n"
           << "  \"doall_delay_us\": " << doall_delay << ",\n"
           << "  \"reduction_delay_us\": " << reduction_delay << ",\n"
           << "  \"speedup\": " << speedup << "\n"
           << "}" << std::endl;
    if (!output) {
        std::cerr << "Could not write the results" << (file_name != nullptr ? std::string(" to ") + file_name : "")
                  << std::endl;
        return 1;
    }
    return 0;
}
