#include <algorithm>
#include "commons.h"
#include "reduction_bench.h"

// Runs all Benchmarks
void RunBenchmarks();

std::string bench_name = "REDUCTION";

int main(int argc, char **argv) {

    ParseArgs(argc, argv);

    PrintCompilerVersion();

    if (SAVE_FOR_EXTRAP) {
        RemoveBench(bench_name);
    }

    RunBenchmarks();

    return 0;
}

void RunBenchmarks() {
    unsigned long long minimum_iterations = *std::min_element(NUMBER_OF_ITERATIONS.begin(), NUMBER_OF_ITERATIONS.end());

    for (unsigned long long i = 1; i <= minimum_iterations; i = i * 2) {
        num_tasks = i;
        grainsize = i;
        Benchmark(bench_name, "TASKLOOP_NUM_TASKS_" + std::to_string(num_tasks), ReductionTaskloopNumTasks,
                  Reference);
        Benchmark(bench_name, "TASKLOOP_GRAINSIZE_" + std::to_string(grainsize), ReductionTaskloopGrainsize,
                  Reference);
    }

    Benchmark(bench_name, "FOR", ReductionFor, Reference);
    Benchmark(bench_name, "TASKLOOP", ReductionTaskloop, Reference);
    Benchmark(bench_name, "TASK", ReductionTask, Reference);
    Benchmark(bench_name, "TASKGROUP", ReductionTaskgroup, Reference);

}
