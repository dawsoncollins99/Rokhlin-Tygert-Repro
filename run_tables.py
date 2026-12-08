"""Reproduce Tables 1-4 of Rokhlin & Tygert (PNAS 2008).

Usage:  python run_tables.py
Writes results/tables_1_2.csv and results/tables_3_4.csv.

Every function below is a stub: its docstring says what to implement.
"""

# TODO: set the OMP_NUM_THREADS environment variable to "1" here, BEFORE
# numpy is imported, so every run is single-threaded like the paper's.

import csv
import time

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import numpy as np

import rtls

N_TRIALS = 10
SEED = 0

# Tables 1 and 2: m fixed, n varies, l = 4n, target eps_rel <= 0.5e-14
TABLES_1_2 = [(32768, n, 4 * n) for n in (64, 128, 256, 512)]
TARGET_1_2 = 0.5e-14

# Tables 3 and 4: n = 256, m varies, l = 1024, target eps_rel <= 0.5e-10
TABLES_3_4 = [(m, 256, 1024) for m in (2048, 4096, 8192, 16384, 32768, 65536)]
TARGET_3_4 = 0.5e-10

FIELDS = ["m", "n", "l", "t_direct", "t_rand", "speedup",
          "kappa", "iterations", "eps_rel"]

# results/ sits next to this script, so the command works from any folder
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def run_row(m, n, l, target, rng):
    """Compute one row of the paper's tables.

      1. A, b = rtls.make_problem(m, n, rng), the same A and b for every trial.
      2. Time rtls.direct(A, b) once with time.perf_counter() -> t_direct.
      3. For each of N_TRIALS trials:
           p = rtls.draw_srft(m, l, rng)
           tracking run: rtls.solve(A, b, p, target=target) -> i, eps, R, piv
           kappa = rtls.kappa_preconditioned(A, R, piv)
           timing run:   rtls.solve(A, b, p, n_iter=i), timed with
                         time.perf_counter()
      4. Return a dict with keys FIELDS: t_rand is the mean time over trials;
         kappa, iterations and eps_rel are the worst (largest) over trials;
         speedup = t_direct / t_rand.
    """
    A, b = rtls.make_problem(m, n, rng)
    t_direct_start = time.perf_counter()
    rtls.direct(A, b)
    t_direct = time.perf_counter() - t_direct_start
    times, kappas, iters, epss = [], [], [], []
    for trial in range(N_TRIALS):
        p = rtls.draw_srft(m, l, rng)
        _, i, eps, R, piv = rtls.solve(A, b, p, target=target)
        kappas.append(rtls.kappa_preconditioned(A, R, piv))
        iters.append(i)
        epss.append(eps)
        t_start = time.perf_counter()
        rtls.solve(A, b, p, n_iter=i)
        times.append(time.perf_counter() - t_start)
    t_rand = np.mean(times)
    row = dict(m=m, n=n, l=l, t_direct=t_direct, t_rand=t_rand,
               speedup=t_direct / t_rand, kappa=max(kappas),
               iterations=max(iters), eps_rel=max(epss))
    print(row, flush=True)
    return row


def write_csv(path, rows):
    """Write rows (dicts with keys FIELDS) to path with csv.DictWriter,
    creating the results/ folder if needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    """Run every row of TABLES_1_2 and TABLES_3_4 with
    rng = np.random.default_rng(SEED), and write results/tables_1_2.csv and
    results/tables_3_4.csv."""
    rng = np.random.default_rng(SEED)
    rows_1_2 = [run_row(m, n, l, TARGET_1_2, rng) for m, n, l in TABLES_1_2]
    write_csv(os.path.join(RESULTS_DIR, "tables_1_2.csv"), rows_1_2)
    rows_3_4 = [run_row(m, n, l, TARGET_3_4, rng) for m, n, l in TABLES_3_4]
    write_csv(os.path.join(RESULTS_DIR, "tables_3_4.csv"), rows_3_4)


if __name__ == "__main__":
    main()
