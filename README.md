# Reproducing Rokhlin & Tygert (2008)

A Python reproduction of Tables 1–4 of V. Rokhlin and M. Tygert, "A fast randomized algorithm for overdetermined linear least-squares regression," *PNAS* 105(36), 13212–13217 (2008). MATH 510 final project.

## Setup

Requires Python 3.13 (tested with 3.13.3).

```
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the tables

```
python run_tables.py
```

This takes about 5 minutes and needs about 1–2 GB of RAM on the machine below. All runs are single-threaded. Each row is printed as it finishes, and each table's CSV is written when the table is complete.

| Paper | Output file | Setting |
|---|---|---|
| Tables 1 and 2 | `results/tables_1_2.csv` | m = 32768, n = 64–512, l = 4n, target eps_rel ≤ 0.5e-14 |
| Tables 3 and 4 | `results/tables_3_4.csv` | n = 256, m = 2048–65536, l = 1024, target eps_rel ≤ 0.5e-10 |

Columns:

- `t_direct`: time in seconds for the classical solver (pivoted Householder QR), timed once per row
- `t_rand`: time in seconds for the randomized algorithm, averaged over 10 trials
- `speedup`: `t_direct / t_rand`
- `kappa`: condition number of the preconditioned matrix A P⁻¹, worst over 10 trials
- `iterations`: conjugate gradient iterations needed to reach the target eps_rel, worst over 10 trials
- `eps_rel`: relative precision, Eq. [38] of the paper, worst over 10 trials

## Files

- `rtls.py`: the test problem, the SRFT, the randomized solver and the QR baseline
- `run_tables.py`: runs the experiments and writes the CSVs

## Machine used for the reported results

MacBook Air (Apple M3, 8 GB RAM), macOS 26.6.2; Python 3.13.3, NumPy 2.5.5, SciPy 1.18.1, Numba 0.68.1.

## Differences from the paper

- **Language and baseline.** Python with NumPy, SciPy and Numba instead of Fortran 77. The classical solver is LAPACK's pivoted Householder QR, called through `scipy.linalg.lstsq(..., lapack_driver="gelsy")`.
- **Threads.** All runs are single-threaded (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` are set to 1), matching the paper's single core.
- **Test matrices.** U and V are orthonormalized with Householder QR (`numpy.linalg.qr`) rather than Gram–Schmidt. The column spaces are the same; individual columns may differ by unit-modulus factors.
- **Right-hand side.** The paper does not specify y in b = 10⁻³w + Ay. Here Ay = Uc for a random complex Gaussian vector c, scaled so that ‖b‖ = 1.
- **SRFT.** The rows kept by S are drawn without replacement (the paper's analysis draws them i.i.d.). F is applied as a full FFT followed by row selection, costing O(m log m) per column, instead of a subsampled FFT costing O(m log l).
- **Stopping rule and timing.** The paper does not describe its stopping rule. Here a tracking run computes eps_rel exactly after every iteration (possible because the optimal residual 10⁻³ is known) and stops at the first iteration that meets the target. `t_rand` times a second run of exactly that many iterations with the same random T and no accuracy checks. As a result, some iteration counts are lower than the paper's, and eps_rel sits just below the target.
- **kappa.** Computed from the singular values of A P⁻¹, outside the timed run, and reported as the worst over the 10 trials. The paper does not say how its κ column was summarized.
