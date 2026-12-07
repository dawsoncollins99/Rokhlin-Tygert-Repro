# Reproducing Rokhlin & Tygert (2008)

A Python reproduction of Tables 1–4 of V. Rokhlin and M. Tygert, "A fast randomized algorithm for overdetermined linear least-squares regression," *PNAS* 105(36), 13212–13217 (2008). MATH 510 final project.

## Setup

Requires Python [version].

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the tables

```
python run_tables.py
```

This takes about [N] minutes and needs about 1–2 GB of RAM on the machine below. All runs are single-threaded.

| Paper | Output file | Setting |
|---|---|---|
| Tables 1 and 2 | `results/tables_1_2.csv` | m = 32768, n = 64–512, l = 4n |
| Tables 3 and 4 | `results/tables_3_4.csv` | n = 256, m = 2048–65536, l = 1024 |

Columns: `t_direct` (pivoted Householder QR), `t_rand` (mean over 10 trials), `speedup`, `kappa` (condition number after preconditioning), `iterations` and `eps_rel` (worst over 10 trials).

## Files

- `rtls.py`: the test problem, the SRFT, the randomized solver and the QR baseline
- `run_tables.py`: runs the experiments and writes the CSVs

## Machine used for the reported results

[CPU], [RAM], [OS]; Python [ ], NumPy [ ], SciPy [ ], Numba [ ].

## Differences from the paper

- [Python with NumPy, SciPy and Numba instead of Fortran 77; the baseline is LAPACK's pivoted QR (`gelsy`).]
- [U and V are orthonormalized with Householder QR (`numpy.linalg.qr`) rather than Gram–Schmidt.]
- [Iteration counts and eps_rel come from a tracking run; times come from a second run of exactly that many iterations with the same random T.]
- [...]
