"""Run all coursework experiments from the project directory."""
import argparse
from threadpoolctl import threadpool_limits
from churn_analysis import run_experiment

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    # Prevent nested BLAS parallelism from using excessive CPU resources.
    with threadpool_limits(limits=1):
        run_experiment(jobs=args.jobs)
