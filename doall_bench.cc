#include <algorithm>
#include "doall_bench.h"
#include "commons.h"

// Runs all microbenchmarks
void RunBenchmarks();

std::string bench_name = "DOALL_" + std::to_string(ARRAY_SIZE);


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
    Benchmark(bench_name, "DOALL", TestDoAll, ReferenceWithoutArray);
    Benchmark(bench_name, "SHARED", TestDoAllShared, ReferenceWithArray);
    Benchmark(bench_name, "SEPARATED", TestDoallSeparated, ReferenceWithArray);
    Benchmark(bench_name, "FIRSTPRIVATE", TestDoallFirstprivate, ReferenceWithArray);
    Benchmark(bench_name, "PRIVATE", TestDoallPrivate, ReferenceWithArray);
    Benchmark(bench_name, "COPYIN", TestCopyin, ReferenceWithArray);
    Benchmark(bench_name, "COPY_PRIVATE", TestCopyPrivate, ReferenceWithArray);
}
