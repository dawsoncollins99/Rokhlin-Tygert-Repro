"""Randomized least-squares solver of Rokhlin & Tygert (PNAS 2008).

Notation follows the paper: A is m x n with m >= n, T is the l x m SRFT,
E = T A is the sketch, and P = R Pi is the preconditioner from the pivoted
QR factorization of E.

Every function below is a stub: its docstring says what to implement.
"""

import numpy as np
from numba import njit
from scipy.linalg import lstsq, qr, solve_triangular

KAPPA_A = 1e6     # condition number of the test matrices, Eq. [36]
DELTA_MIN = 1e-3  # optimal residual of the test problems, Eq. [39]


# --------------------------------------------------------------- test problem

def make_problem(m, n, rng):
    """Build the paper's test problem, Eqs. [34]-[37].

    Returns (A, b): A is m x n complex with kappa(A) = 1e6, and b is a complex
    unit vector with min_y ||A y - b|| = 1e-3 exactly.

    Steps:
      1. U: orthonormalize an m x n matrix of i.i.d. complex Gaussians
         (np.linalg.qr). V: the same for an n x n matrix.
         A complex Gaussian array: rng.standard_normal(shape)
         + 1j * rng.standard_normal(shape).
      2. Sigma_kk = 10**(-6 (k-1)/(n-1)) for k = 1..n, and A = U Sigma V^*.
      3. w: a complex Gaussian m-vector with its part in range(U) removed,
         w - U (U^* w), then normalized to unit length.
      4. z: U times a complex Gaussian n-vector, scaled so ||z||^2 = 1 - 1e-6.
      5. b = 1e-3 w + z. Then ||b|| = 1 and the optimal residual is 1e-3 w.
    """
    M_U = rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))
    U, _ = np.linalg.qr(M_U, mode="reduced")
    M_V = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    V, _ = np.linalg.qr(M_V, mode="reduced")
    Sigma = np.diag(10 ** (-6 * np.arange(n) / (n - 1)))
    A = U @ Sigma @ V.conj().T
    w = rng.standard_normal(m) + 1j * rng.standard_normal(m)
    w -= U @ (U.conj().T @ w)
    w /= np.linalg.norm(w)
    c = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    z = U @ c
    z *= np.sqrt(1 - 1e-6) / np.linalg.norm(z)
    b = 1e-3 * w + z
    return A, b
    


def eps_rel(A, x, b):
    """Return (||A x - b|| - DELTA_MIN) / (KAPPA_A * DELTA_MIN), Eq. [38]."""
    return (np.linalg.norm(A @ x - b) - DELTA_MIN) / (KAPPA_A * DELTA_MIN)


# ----------------------------------------------------------------- the SRFT

def draw_srft(m, l, rng):
    """Draw the random ingredients of the l x m SRFT T = S F D H, Eqs. [7]-[11].

    Returns a dict with:
      "d"                 m unit-modulus numbers (diagonal of D)
      "s"                 l distinct row indices from range(m), drawn without
                          replacement (the paper's implementation choice)
      "zeta", "zeta_t"    m unit-modulus numbers each (diagonals of Z and Z~)
      "perm", "perm_t"    random permutations of range(m) (Pi and Pi~)
      "theta", "theta_t"  m - 1 angles each, uniform on [0, 2 pi)
                          (Theta and Theta~)

    A unit-modulus number is exp(2 pi i u) with u uniform on [0, 1).
    """
    random_dictionary = {}
    random_dictionary["d"] = np.exp(2j * np.pi * rng.uniform(size=m))
    random_dictionary["s"] = rng.choice(m, size=l, replace=False)
    random_dictionary["zeta"] = np.exp(2j * np.pi * rng.uniform(size=m))
    random_dictionary["zeta_t"] = np.exp(2j * np.pi * rng.uniform(size=m))
    random_dictionary["perm"] = rng.permutation(m)
    random_dictionary["perm_t"] = rng.permutation(m)
    random_dictionary["theta"] = 2 * np.pi * rng.uniform(size=m-1)
    random_dictionary["theta_t"] = 2 * np.pi * rng.uniform(size=m-1)
    return random_dictionary


@njit(cache=True)
def givens_chain(X, theta):
    """Overwrite X (m x k) with Theta X, where Theta = G_1 G_2 ... G_{m-1}, Eq. [10].

    G_k rotates rows k and k+1 (1-based) by the 2 x 2 block
        [ cos(theta_k)   sin(theta_k) ]
        [-sin(theta_k)   cos(theta_k) ].
    Since Theta X = G_1 (G_2 ( ... (G_{m-1} X))), the LAST rotation acts first.
    In 0-based terms: for j = m-2, m-3, ..., 0, rotate rows j and j+1 using
    theta[j], updating both entries of every column from their old values.

    Numba compiles this function: write it as plain for-loops over j and the
    columns (no slicing tricks). Modify X in place and return nothing.
    """
    for j in range(X.shape[0] - 2, -1, -1): 
        c = np.cos(theta[j])
        s = np.sin(theta[j])
        for col in range(X.shape[1]):
            xj = X[j, col]
            xj1 = X[j + 1, col]
            X[j, col] = c * xj + s * xj1
            X[j + 1, col] = -s * xj + c * xj1


def apply_H(X, p):
    """Return H X for an m x k matrix X, where H = Theta Pi Z Theta~ Pi~ Z~, Eq. [9].

    Apply the factors right to left:
      Z~      scale row i by p["zeta_t"][i]
      Pi~     reorder the rows with p["perm_t"]
      Theta~  givens_chain with p["theta_t"]
      then Z, Pi and Theta the same way with p["zeta"], p["perm"], p["theta"].
    X may be overwritten.
    """
    X *= p["zeta_t"][:, np.newaxis]
    X[:] = X[p["perm_t"], :]
    givens_chain(X, p["theta_t"])
    X *= p["zeta"][:, np.newaxis]
    X[:] = X[p["perm"], :]
    givens_chain(X, p["theta"])

    return X


def apply_srft(X, p):
    """Return T X = S F D H X (l x k) for an m x k matrix X, Eqs. [7]-[8].

      1. H X with apply_H.
      2. D: scale row i by p["d"][i].
      3. F: unitary DFT down each column, np.fft.fft(..., axis=0, norm="ortho").
      4. S: keep the rows p["s"].

    To sketch A and b in one pass, call this on np.column_stack([A, b]).
    """
    X = apply_H(X, p)
    X *= p["d"][:, np.newaxis]
    X = np.fft.fft(X, axis=0, norm="ortho")
    return X[p["s"], :]


# ------------------------------------------------------ preconditioned CGLS

def apply_Pinv(v, R, piv):
    """Return P^{-1} v, where P = R Pi and E[:, piv] = Q R.

    P^{-1} = Pi^{-1} R^{-1}: solve R w = v (solve_triangular), then put w
    back in the original order, x[piv] = w.
    """
    w = solve_triangular(R, v, lower=False)
    x = np.empty_like(w)
    x[piv] = w
    return x


def apply_PinvH(u, R, piv):
    """Return P^{-*} u = R^{-*} Pi u.

    Reorder first, u[piv], then solve R^* z = u[piv]
    (solve_triangular with trans="C").
    """
    u_piv = u[piv]
    z = solve_triangular(R, u_piv, lower=False, trans="C")
    return z


def cgls(A, b, R, piv, y0, n_iter=None, target=None, maxiter=200):
    """Preconditioned CGLS on min_y ||A P^{-1} y - b||, from y0 (Step 4).

    This is plain CGLS with A replaced by C = A P^{-1}:
      C p   = A @ apply_Pinv(p, R, piv)
      C^* r = apply_PinvH(A^* r, R, piv)

    For A^* r, use np.conj(A.T @ np.conj(r)). Writing A.conj().T would copy
    all of A on every iteration.

    Two modes:
      timing   (n_iter given)  run exactly n_iter iterations, nothing extra.
      tracking (target given)  after each iteration form x = P^{-1} y,
                               compute eps_rel(A, x, b), and stop once it is
                               <= target (or after maxiter iterations).

    Returns (y, iterations, eps): eps is the last eps_rel in tracking mode and
    None in timing mode.
    """
    y = y0.copy()
    r = b - A @ apply_Pinv(y, R, piv)
    s = apply_PinvH(np.conj(A.T @ np.conj(r)), R, piv)
    p = s.copy()
    gamma = np.vdot(s, s).real
    eps = None

    if n_iter is not None:
        # Timing mode: exactly n_iter iterations, no extra work.
        for k in range(n_iter):
            q = A @ apply_Pinv(p, R, piv)
            alpha = gamma / np.vdot(q, q).real
            y += alpha * p
            r -= alpha * q
            s = apply_PinvH(np.conj(A.T @ np.conj(r)), R, piv)
            gamma_new = np.vdot(s, s).real
            p = s + (gamma_new / gamma) * p
            gamma = gamma_new
    else:
        for k in range(maxiter):
            q = A @ apply_Pinv(p, R, piv)
            alpha = gamma / np.vdot(q, q).real
            y += alpha * p
            r -= alpha * q
            x = apply_Pinv(y, R, piv)
            eps = eps_rel(A, x, b)
            if eps <= target:
                break
            s = apply_PinvH(np.conj(A.T @ np.conj(r)), R, piv)
            gamma_new = np.vdot(s, s).real
            p = s + (gamma_new / gamma) * p
            gamma = gamma_new

    return y, k + 1, eps

    


# ------------------------------------------------------------ the algorithm

def solve(A, b, p, n_iter=None, target=None):
    """Steps 1-5 of the algorithm for one SRFT draw p (from draw_srft).

      1. Sketch [A b] in one pass with apply_srft; split it into E = T A and T b.
      2. Pivoted QR of E: qr(E, mode="economic", pivoting=True) gives Q, R, piv
         with E[:, piv] = Q R, so P = R Pi.
      3. Starting point y0 = Q^* (T b). (In x-coordinates this is the
         sketch-and-solve solution z = P^{-1} y0.)
      4. y from cgls(A, b, R, piv, y0, n_iter=n_iter, target=target).
      5. x = apply_Pinv(y, R, piv).

    Pass the same p to the tracking run and the timing run so they use the
    same T. Returns (x, iterations, eps, R, piv).
    """
    TAb = apply_srft(np.column_stack([A, b]), p)
    E = TAb[:, :-1]
    Tb = TAb[:, -1]
    Q, R, piv = qr(E, mode="economic", pivoting=True)
    y0 = Q.conj().T @ Tb
    y, iterations, eps = cgls(A, b, R, piv, y0, n_iter=n_iter, target=target)
    x = apply_Pinv(y, R, piv)
    return x, iterations, eps, R, piv


def kappa_preconditioned(A, R, piv):
    """Condition number of A P^{-1}, for the kappa column. Not timed.

    A P^{-1} = A[:, piv] R^{-1}. Form it with solve_triangular (it solves
    R^T C^T = A[:, piv]^T), then return the ratio of its largest to smallest
    singular value (np.linalg.svd with compute_uv=False).
    """
    C = solve_triangular(R, A[:, piv].T, lower=False, trans="T").T
    sv = np.linalg.svd(C, compute_uv=False)
    return sv[0] / sv[-1]


def direct(A, b):
    """Classical solver for the t_0 column: pivoted Householder QR via
    lstsq(A, b, lapack_driver="gelsy"). Return x."""
    return lstsq(A, b, lapack_driver="gelsy")[0]
