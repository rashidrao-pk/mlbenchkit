import os


## 1. asv — A Simple Benchmark Suite

# pip install asv
def time_sklearn_train():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=5000, n_features=20)
    model = RandomForestClassifier()
    model.fit(X, y)



# 2. perf / perfplot — Microbenchmarking
# !pip install perfplot --quiet
import perfplot

def train_small():
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    X, y = np.random.randn(10000, 50), np.random.randint(0, 2, 10000)
    LogisticRegression(max_iter=100).fit(X, y)

perfplot.show(
    setup=lambda n: n,
    kernels=[lambda n: train_small()],
    n_range=[1],
    xlabel="Machine Benchmark"
)



## 3. pyperformance (Python official benchmark suite)

# !pip install pyperformance --quiet
# !pyperformance run



## 4. Custom ML Workloads + timeit/time.perf_counter

import time

start = time.perf_counter()
# your ML code here
end = time.perf_counter()

print(f"Elapsed: {end - start:.4f} seconds")



## 5. Benchmarking with ML Libraries’ Built-in Tools

import torch
import torch.utils.benchmark as benchmark

t0 = benchmark.Timer(
    stmt="torch.mm(a, b)",
    globals={
        "a": torch.randn(1000, 1000),
        "b": torch.randn(1000, 1000),
    }
)
print(t0.timeit(100))



## ## Example: Quick Script to Compare Machines

def get_test_classification(list_of_ns = [1000, 5000, 10000]):
    import time, json
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier

    results = {}

    for n in list_of_ns:
        X, y = make_classification(n_samples=n, n_features=50)
        model = RandomForestClassifier()

        start = time.perf_counter()
        model.fit(X, y)
        end = time.perf_counter()

        results[n] = end - start

    with open("benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)


import argparse
import json
###########################################
if __name__ == "__main__":
    argparse = argparse.ArgumentParser(add_help=False,
                                       description="Run classification benchmarks and save results to benchmark_results.json"
                                       '--optimize', action='store_true',
                                       help='Enable optimizations during testing'
                                       )
    args = argparse.parse_args()

    get_test_classification()