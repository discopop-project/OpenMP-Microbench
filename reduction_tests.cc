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

#include "reduction_bench.h"

unsigned long long num_tasks = 1;
unsigned long long grainsize = 1;

// allocate variables right away to reduce measured work
static unsigned int threads;
static unsigned long long int iterations;
static unsigned long workload;
static unsigned long directive;

void ReductionFor(const DataPoint& data) {
    threads = data.threads;
    iterations = data.iterations;
    workload = data.workload;

    for (int rep = 0; rep < data.directive; rep++) {
        float var = 0;
        #pragma omp parallel for reduction(+ : var) shared(iterations, workload) default(none) num_threads(threads)
        for (int i = 0; i < iterations; i++) {
            DELAY(workload, i)
            var = var + DELAY_A;
        }
    }
}

void ReductionTask(const DataPoint& data) {
    threads = data.threads;
    iterations = data.iterations;
    workload = data.workload;

    for (int rep = 0; rep < data.directive; rep++) {
        float var = 0;
        #pragma omp parallel for reduction(task, + : var) shared(iterations, workload) default(none) num_threads(threads)
        for (int i = 0; i < iterations; i++) {
            #pragma omp task in_reduction(+ : var) default(none) shared(i, workload)
            {
                DELAY(workload, i)
                var = var + DELAY_A;
            }
        }
    }
}

void ReductionTaskgroup(const DataPoint& data) {
    threads = data.threads;
    iterations = data.iterations;
    workload = data.workload;
    directive = data.directive; // TODO this assignment is not in the reference!!

    #pragma omp parallel shared(iterations, workload, directive) default(none) num_threads(threads)
    {
        #pragma omp master
        {
            for (int rep = 0; rep < directive; rep++) {
                float var = 0.0;
                #pragma omp taskgroup task_reduction(+ : var)
                for (int i = 0; i < iterations; i++) {
                    #pragma omp task in_reduction(+ : var) default(none) shared(i, workload)
                    {
                        DELAY(workload, i)
                        var = var + DELAY_A;
                    }
                }
            }
        }
    }

}

void ReductionTaskloop(const DataPoint& data) {
    threads = data.threads;
    iterations = data.iterations;
    workload = data.workload;
    directive = data.directive; // TODO this assignment is not in the reference

    #pragma omp parallel default(none) shared(directive, iterations, workload) num_threads(threads)
    {
        #pragma omp master
        {
            for (int rep = 0; rep < directive; rep++) {
                float var = 0;

                #pragma omp taskloop reduction(+ : var) shared(iterations, workload) default(none)
                for (int i = 0; i < iterations; i++) {
                    DELAY(workload, i)
                    var = var + DELAY_A;
                }
            }
        }
    }
}

void ReductionTaskloopNumTasks(const DataPoint& data) {
    threads = data.threads;
    iterations = data.iterations;
    workload = data.workload;
    directive = data.directive; // TODO this assignment is not in the reference

    #pragma omp parallel default(none) shared(directive, iterations, workload, num_tasks) num_threads(threads)
    {
        #pragma omp master
        {
            for (int rep = 0; rep < directive; rep++) {
                float var = 0;
                #pragma omp taskloop reduction(+ : var) shared(iterations, workload) default(none) num_tasks(num_tasks)
                for (int i = 0; i < iterations; i++) {
                    DELAY(workload, i)
                    var = var + DELAY_A;
                }
            }
        }
    }
}

void ReductionTaskloopGrainsize(const DataPoint& data) {
    threads = data.threads;
    iterations = data.iterations;
    workload = data.workload;
    directive = data.directive; // TODO this assignment is not in the reference

    #pragma omp parallel default(none) shared(directive, iterations, workload, grainsize) num_threads(threads)
    {
        #pragma omp master
        {
            for (int rep = 0; rep < directive; rep++) {
                float var = 0;
                #pragma omp taskloop reduction(+ : var) shared(iterations, workload) default(none) grainsize(grainsize)
                for (int i = 0; i < iterations; i++) {
                    DELAY(workload, i)
                    var = var + DELAY_A;
                }
            }
        }
    }
}

void Reference(const DataPoint& data) {
    threads = data.threads; // not used, only here for equal amount of work in Test and Reference
    iterations = data.iterations;
    workload = data.workload;
    
    for (int rep = 0; rep < data.directive; rep++) {
        float var = 0;
        for (int i = 0; i < iterations; i++) {
            DELAY(workload, i)
            var = var + DELAY_A;
        }
    }
}

