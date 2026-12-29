# Overhead measuring for OpenMP 5.2

## Description

## How to use
1. Build the repository with 
    ```bash 
    cmake .
    make all
    ```
2. Edit the config files
    ```
    configGPU.ini           for GPUOffloading
    configTaskTree.ini      for TaskTree 
    config.ini              for everything else
    ```
3. Run the benchmark. The config file is automatically detected if it's in the same directory
4. Look at the output with Extra-P or in the stdout

## Quick calibration
`calibration_bench` measures the values a tool needs to decide which loops are worth being parallelized on this machine. It takes about a second and has no config file:
```bash
cmake -S . -B build
cmake --build build --target calibration_bench
build/calibration_bench -T 8 -O calibration.json
```
Without `-T`, it uses the number of threads of the OpenMP runtime (`OMP_NUM_THREADS` or all CPUs), without `-O`, it prints the results:
```json
{
  "threads": 8,
  "doall_delay_us": 16.8,
  "reduction_delay_us": 33.5,
  "speedup": 6.6
}
```
- `doall_delay_us`, `reduction_delay_us`: overhead (see the tests `DOALL` and `FOR`) of a loop with one tiny iteration per thread, i.e. the time to start and end it. The loops follow each other directly; after longer serial parts, starting a loop takes more time.
- `speedup`: sequential / parallel time of a compute-bound loop, i.e. an upper bound for real loops.

The delays depend on the OpenMP runtime, so use the compiler of the program to be parallelized. Other processes on the machine lower the speedup considerably. Unlike the other benchmarks, this one does not need `omp.h`. It exits with an error if the compiler does not support OpenMP or if the requested number of threads is not available.

### Python package
The package `discopop-openmp-microbench` contains the sources of the calibration and compiles them when it runs, not during the installation. In the checkout, install it with `pip install .`:
```bash
discopop_openmp_microbench -T 8 -O calibration.json --compiler clang++
```
```python
from discopop_openmp_microbench import CalibrationError, calibrate
result = calibrate(threads=8)  # result.doall_delay_us, result.reduction_delay_us, result.speedup, ...
```
The default compiler is `$CXX` (unless it is a wrapper of DiscoPoP), otherwise `clang++` or the newest `clang++-<N>`. `g++` has to be selected explicitly, as its OpenMP runtime has other delays.

### Releases of the Python package
A release is a change of the file `VERSION` merged into `master`: after the successful CI run of this push, the workflow "Release" publishes the package if this version is not on PyPI yet, and tags the commit with `v<version>`. The version alone decides whether it is a pre-release (e.g. `0.2.0a1`). If a release failed, start the workflow manually on `master`.

The upload uses [trusted publishing](https://docs.pypi.org/trusted-publishers/): PyPI has to know this repository, the workflow `release.yml` and the environment `pypi`.

## How to set a different compiler
This make file is automatically created by cmake with the CMakeList.txt, which uses the system's standard compiler.
If you want to set a different compiler, you can define it and build the project the following way:

```bash
export CXX=/path/to/compiler cmake /path/to/this/repo
make all
```

## How to compile for GPU
If the compiler is set up correctly with all functionality needed for offloading code for your GPU, then the compilation process is no different from those described above.

## Parameter Description
### config.ini
| Parameter       | Description                                                                                                                                                    |
|-----------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Repetitions     | Space separated list of the number of repetitions of each microbenchmark                                                                                       |
| Threads         | Space separated list of the number of threads to be used for benchmarking                                                                                      |
| Iterations      | Space separated list of the number of times the workload should be repeated (for taskbench this is the number of tasks)                                        |
| Workload        | Space separated list of the amount of workload in each loop iteration                                                                                          |
| Directive       | The number of times a directive should be repeated                                                                                                             |
| ExtraP          | Whether the output should be saved as a Extra-P-readable JSON format                                                                                           |
| Quiet           | If set to true, the results will not get printed to stdout                                                                                                     |
| EPCC            | [EXPERIMENTAL] Enables EPCC-style overhead calculations. <br/> BEWARE: Some microbenchmarks behave differently than EPCC and therefore have different results  |
| ClampLow        | Clamp low/negative overheads to 1.0 (ExtraP does not like values less than 1)                                                                                  |
| EmptyParallelRegion | Add an empty parallel region before the benchmark is run. <br/>(Most OpenMP implementations have more overhead when creating threads for the first time.)  |


### configGPU.ini
| Parameter   | Description                                                                             |
|-------------|-----------------------------------------------------------------------------------------|
| Repetitions | Space separated list of the number of repetitions of each microbenchmark                |
| Threads     | Space separated list of the amount of threads per team on the GPU                       |
| Teams       | Space separated list of the amount of teams on the GPU                                  |
| Iterations  | Space separated list of the amount of times the workload should be repeated  on the GPU |
| ArraySizes  | Space separated list of the amount of floats that should be transferred to the GPU      |
| Workload    | Space separated list of the amount of workload in each iteration                        |
| Reference   | The amount of CPU threads the GPU overhead is calculated with (default = max threads)   |
| Directive   | The amount of times a directive should be repeated                                      |
| ExtraP      | Whether the output should be saved as a ExtraP-readable JSON format                     |
| Quiet       | If set to true the results wont get printed to stdout                                   |
### configTaskTree.ini
| Parameter   | Description                                                              |
|-------------|--------------------------------------------------------------------------|
| Repetitions | Space separated list of the number of repetitions of each microbenchmark |
| Children    | Space separated list of the amount of children that each node creates    |
| Tasks       | Space separated list of the total amount of tasks that should be created |
| Workload    | Space separated list of the amount of workload for each task             |
| ExtraP      | Whether the output should be saved as a ExtraP-readable JSON format      |
| Quiet       | If set to true the results wont get printed to stdout                    |

## Example Configuration
### config.ini
```ini
Repetitions=10
Threads=16 12 8 4 2
Iterations=100 1000 2000 4000 5000
Workload=10 50 100 200 500 1000
Directive=5
ExtraP=true
Quiet=false
EPCC=false
```
### configGPU.ini
```ini
Repetitions=10
Threads=10
Teams=5
Iterations=10
ArraySizes=1000
Workload=100
Reference=8
ExtraP=true
Quiet=true
```
### configTaskTree.ini
```ini
Repetitions=10 
Children=4 2 1
Tasks=10 20 1000
Workload=1 20 50
ExtraP=true
Quiet=true
```
### Publication

1. Seyed Ali Mohammadi, Lukas Rothenberger, Gustavo de Morais, Bertin Nico Görlich, Erik Lille, Hendrik Rüthers, and Felix Wolf. 2023. Filtering and Ranking of Code Regions for Parallelization via Hotspot Detection and OpenMP Overhead Analysis. In Proceedings of the SC '23 Workshops of The International Conference on High Performance Computing, Network, Storage, and Analysis (SC-W '23). Association for Computing Machinery, New York, NY, USA, 1368–1379. https://doi.org/10.1145/3624062.3624206

### Citation

Please cite in your publications if it helps your research:

	@inproceedings{10.1145/3624062.3624206,
		author = {Mohammadi, Seyed Ali and Rothenberger, Lukas and de Morais, Gustavo and G\"{o}rlich, Bertin Nico and Lille, Erik and R\"{u}thers, Hendrik and Wolf, Felix},
		title = {Filtering and Ranking of Code Regions for Parallelization via Hotspot Detection and OpenMP Overhead Analysis},
		year = {2023},
		isbn = {9798400707858},
		publisher = {Association for Computing Machinery},
		address = {New York, NY, USA},
		url = {https://doi.org/10.1145/3624062.3624206},
		doi = {10.1145/3624062.3624206},
		booktitle = {Proceedings of the SC '23 Workshops of The International Conference on High Performance Computing, Network, Storage, and Analysis},
		pages = {1368–1379},
		numpages = {12},
		keywords = {parallelization overhead, expected benefits, OpenMP microbenchmarks, Hotspot detection, ranking, performance analysis},
		location = {Denver, CO, USA},
		series = {SC-W '23}
	}
