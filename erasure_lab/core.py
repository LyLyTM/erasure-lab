"""Exact finite-population analogue of concept erasure as a finite-sample
problem (Kaleem, arXiv:2612.27328v1).

Populations are finite sets of atoms with rational coordinates, a binary
attribute ``s`` and a binary task label ``y`` (both in {-1, +1}).  Erasers
(mean-difference projection, LEACE, INLP, SAE-style trimming, decoder
atom-span projection and the hybrid) are exact rational projectors or
exact rational edits.  Fitting samples are enumerated completely: the
distribution of the sample class-mean difference is built by integer
convolution, so expected held-out leakage over *all* fitting samples of a
given size is an exact ``Fraction``.  The leakage probe is an LDA probe
(the paper uses logistic regression; LDA is the closed-form analogue) or
the Bayes-optimal probe; the plug-in prediction of Eq. (3) and the
large-dimension Gaussian Monte Carlo are float and labelled as such.
"""

from fractions import Fraction
from itertools import combinations, product
from math import comb, erf, exp, log, pi, sqrt
import random
from functools import lru_cache

F = Fraction


# --------------------------------------------------------------------------
# exact rational linear algebra (small dense matrices, tuples of tuples)
# --------------------------------------------------------------------------

def vec(*xs):
    return tuple(F(x) for x in xs)


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), F(0))


def vadd(a, b):
    return tuple(x + y for x, y in zip(a, b))


def vsub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def vscale(c, a):
    return tuple(c * x for x in a)


def norm2(a):
    return dot(a, a)


def identity(d):
    return tuple(tuple(F(1) if i == j else F(0) for j in range(d))
                 for i in range(d))


def mat_vec(M, a):
    return tuple(dot(row, a) for row in M)


def mat_mat(A, B):
    Bt = list(zip(*B))
    return tuple(tuple(dot(row, col) for col in Bt) for row in A)


def transpose(M):
    return tuple(tuple(M[i][j] for i in range(len(M)))
                 for j in range(len(M[0])))


def mat_add(A, B):
    return tuple(tuple(x + y for x, y in zip(ra, rb)) for ra, rb in zip(A, B))


def mat_sub(A, B):
    return tuple(tuple(x - y for x, y in zip(ra, rb)) for ra, rb in zip(A, B))


def outer(a, b):
    return tuple(tuple(x * y for y in b) for x in a)


def solve(M, b):
    """Exact Gauss-Jordan solve M x = b (M invertible)."""
    d = len(M)
    rows = [list(M[i]) + [b[i]] for i in range(d)]
    for col in range(d):
        piv = next(r for r in range(col, d) if rows[r][col] != 0)
        rows[col], rows[piv] = rows[piv], rows[col]
        pv = rows[col][col]
        rows[col] = [x / pv for x in rows[col]]
        for r in range(d):
            if r != col and rows[r][col] != 0:
                f = rows[r][col]
                rows[r] = [x - f * y for x, y in zip(rows[r], rows[col])]
    return tuple(rows[i][d] for i in range(d))


def inverse(M):
    d = len(M)
    cols = [solve(M, tuple(F(1) if i == j else F(0) for i in range(d)))
            for j in range(d)]
    return transpose(tuple(cols))


def rank_and_basis(vectors):
    """Return a maximal linearly independent subset (exact RREF scan)."""
    basis, rows = [], []
    for v in vectors:
        w = list(v)
        for piv, brow in rows:
            if w[piv] != 0:
                f = w[piv] / brow[piv]
                w = [x - f * y for x, y in zip(w, brow)]
        piv = next((i for i, x in enumerate(w) if x != 0), None)
        if piv is not None:
            rows.append((piv, w))
            basis.append(v)
    return basis


@lru_cache(maxsize=None)
def left_nullspace(P):
    """Basis of {u : u^T P = 0} via RREF of P^T (exact)."""
    d = len(P)
    rows = [list(r) for r in transpose(P)]
    pivots, r = [], 0
    for col in range(d):
        piv = next((i for i in range(r, d) if rows[i][col] != 0), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        pv = rows[r][col]
        rows[r] = [x / pv for x in rows[r]]
        for i in range(d):
            if i != r and rows[i][col] != 0:
                f = rows[i][col]
                rows[i] = [x - f * y for x, y in zip(rows[i], rows[r])]
        pivots.append(col)
        r += 1
    free = [c for c in range(d) if c not in pivots]
    out = []
    for fc in free:
        u = [F(0)] * d
        u[fc] = F(1)
        for i, pc in enumerate(pivots):
            u[pc] = -rows[i][fc]
        out.append(tuple(u))
    return out


def solve_psd(sigma, delta):
    """Solve Sigma v = delta for possibly singular PSD Sigma by
    regularising on its nullspace (exact)."""
    try:
        return solve(sigma, delta)
    except StopIteration:
        reg = sigma
        for u in left_nullspace(sigma):
            reg = mat_add(reg, outer(u, u))
        return solve(reg, delta)


# --------------------------------------------------------------------------
# erasers: exact projectors
# --------------------------------------------------------------------------

def projector_mean_diff(delta):
    """P = I - delta delta^T / ||delta||^2 (identity if delta = 0)."""
    d = len(delta)
    n2 = norm2(delta)
    if n2 == 0:
        return identity(d)
    return mat_sub(identity(d), tuple(tuple(x / n2 for x in row)
                                       for row in outer(delta, delta)))


def projector_leace(delta, sigma, shrink=F(0)):
    """LEACE projector for a binary attribute, exact.

    Minimising E||Px - x||^2 subject to P delta = 0 over rank-one updates
    P = I - delta v^T / (v^T delta) gives v proportional to
    Sigma^{-1} delta with Sigma = Cov(X) the *total* covariance, hence
        P = I - delta (Sigma^{-1} delta)^T / (delta^T Sigma^{-1} delta).
    ``shrink`` replaces Sigma by (1-shrink) Sigma + shrink * tr(Sigma)/d I
    (the paper shrinks the covariance estimate by 1e-2).
    """
    d = len(delta)
    if norm2(delta) == 0:
        return identity(d)
    if shrink:
        tr = sum(sigma[i][i] for i in range(d))
        sigma = mat_add(tuple(tuple((1 - shrink) * x for x in row)
                              for row in sigma),
                        tuple(tuple(shrink * tr / d if i == j else F(0)
                                    for j in range(d)) for i in range(d)))
    v = solve_psd(sigma, delta)
    denom = dot(delta, v)
    return mat_sub(identity(d),
                   tuple(tuple(x / denom for x in row)
                         for row in outer(delta, v)))


def projector_span(atoms, dim=None):
    """Orthogonal projector onto the complement of span(atoms), exact:
    P = I - D (D^T D)^{-1} D^T over an independent subset D."""
    d = len(atoms[0]) if atoms else dim
    basis = rank_and_basis(atoms)
    if not basis:
        return identity(d)
    D = transpose(tuple(basis))            # d x k
    Dt = tuple(basis)                      # k x d
    gram_inv = inverse(mat_mat(Dt, D))
    return mat_sub(identity(d), mat_mat(mat_mat(D, gram_inv), Dt))


def inlp_projector(delta, sigma, rounds):
    """INLP analogue: repeatedly train an LDA probe on the current
    edited representation and project out its direction.  The probe
    direction is the LDA direction of the residual representation,
    constrained to the current subspace."""
    d = len(delta)
    P = identity(d)
    cur_delta, cur_sigma = delta, sigma
    directions = []
    for _ in range(rounds):
        if norm2(cur_delta) == 0:
            break
        reg = cur_sigma
        for u in left_nullspace(P):
            reg = mat_add(reg, outer(u, u))
        w = mat_vec(P, solve_psd(reg, cur_delta))
        if norm2(w) == 0:
            break
        directions.append(w)
        step = projector_mean_diff(w)
        P = mat_mat(step, P)
        cur_delta = mat_vec(step, cur_delta)
        cur_sigma = mat_mat(mat_mat(step, cur_sigma), transpose(step))
    return P, directions


# --------------------------------------------------------------------------
# populations
# --------------------------------------------------------------------------

class Pop:
    """Finite population: atoms (x, s, y, weight[, z]) with s, y in
    {-1, +1}; weights are Fractions summing to 1.  ``z`` holds optional
    SAE-style latent activations aligned with a dictionary."""

    def __init__(self, atoms):
        self.atoms = atoms
        self.d = len(atoms[0][0])

    def edited(self, P):
        return Pop([(mat_vec(P, x), s, y, w) + tuple(rest)
                    for (x, s, y, w, *rest) in self.atoms])

    def reweighted(self, weight_fn):
        raw = [(x, s, y, weight_fn(s, y)) + tuple(rest)
               for (x, s, y, w, *rest) in self.atoms]
        tot = sum((a[3] for a in raw), F(0))
        return Pop([(x, s, y, w / tot) + tuple(rest)
                    for (x, s, y, w, *rest) in raw])


def _eps_cube(d, scale):
    return [tuple(scale if bit else -scale for bit in bits)
            for bits in product([0, 1], repeat=d)]


def main_pop():
    """d=2: x = s*A + y*B + eps, A=(1,1/4) attribute, B=(1/4,1) task,
    eps uniform on {+-1/2}^2, s independent of y.  16 atoms."""
    A, B = vec(1, F(1, 4)), vec(F(1, 4), 1)
    atoms = []
    for s in (-1, 1):
        for y in (-1, 1):
            for eps in _eps_cube(2, F(1, 2)):
                x = vadd(vadd(vscale(s, A), vscale(y, B)), eps)
                atoms.append((x, s, y, F(1, 16)))
    return Pop(atoms)


def insample_pop():
    """d=2 without task: x = s*A + eps, eps uniform on
    {+-1} x {+-1/2} (anisotropic, so LEACE, mean-difference and INLP
    projectors genuinely differ).  For exact in-sample enumeration."""
    A = vec(1, F(1, 4))
    atoms = []
    for s in (-1, 1):
        for ex in (-1, 1):
            for ey in (F(-1, 2), F(1, 2)):
                atoms.append((vadd(vscale(s, A), vec(ex, ey)), s, 1,
                              F(1, 8)))
    return Pop(atoms)


# Dictionary (decoder atoms) in d=4 and latent structure for trimming /
# atom-span experiments.  Attribute latents 0,1; task latents 2,3.
DECODER = [
    vec(1, 0, 0, 0),
    vec(1, 1, 0, 0),
    vec(0, 0, 1, 0),
    vec(0, 0, 1, 1),
    vec(0, 1, 0, 1),
    vec(1, 0, 0, 1),
    vec(0, 1, 1, 0),
    vec(1, 1, 1, 1),
]
# Encoder rows of the same latents: coordinates permuted, so the encoder
# span of the attribute latents points at task coordinates instead.
ENCODER = [vec(v[2], v[3], v[0], v[1]) for v in DECODER]
EZ_SALIENT = [F(2), F(1), F(1), F(1), F(1, 2), F(1, 2), F(1, 2), F(1, 2)]
EZ_QUIET = [F(1, 8), F(1, 8), F(1), F(1), F(1, 2), F(1, 2), F(1, 2), F(1, 2)]


def dict_pop():
    """d=4 dictionary population: x = sum_i z_i d_i + s*R + eps with
    z = (1+s, (1+s)/2, 1+y, (1+y)/2, 1/2, 1/2, 1/2, 1/2),
    R = (0,0,1,0) an attribute component outside the span of the two
    attribute decoder atoms, eps uniform on {+-1}^4.  64 atoms."""
    R = vec(0, 0, 1, 0)
    atoms = []
    for s in (-1, 1):
        for y in (-1, 1):
            z = (F(1 + s), F(1 + s, 2), F(1 + y), F(1 + y, 2),
                 F(1, 2), F(1, 2), F(1, 2), F(1, 2))
            base = vscale(s, R)
            for zi, di in zip(z, DECODER):
                base = vadd(base, vscale(zi, di))
            for eps in _eps_cube(4, F(1)):
                atoms.append((vadd(base, eps), s, y, F(1, 64), z))
    return Pop(atoms)


def xor_pop():
    """d=3: x = (s/2, u, s*u), u in {+-1}.  Oracle linear erasure removes
    the first coordinate; the residual (u, s*u) determines s exactly
    (nonlinearly) while every linear probe is at chance."""
    atoms = []
    for s in (-1, 1):
        for u in (-1, 1):
            atoms.append((vec(F(s, 2), u, s * u), s, 1, F(1, 4)))
    return Pop(atoms)


def radius_pop():
    """d=2: s=+1 on the radius-2 axis points, s=-1 on radius-1 axis
    points.  Class means coincide (Delta = 0) so linear erasure does
    nothing, yet ||x|| determines s exactly."""
    atoms = []
    for s, r in ((1, 2), (-1, 1)):
        for x in (vec(r, 0), vec(-r, 0), vec(0, r), vec(0, -r)):
            atoms.append((x, s, 1, F(1, 8)))
    return Pop(atoms)


# --------------------------------------------------------------------------
# moments, probes, leakage (exact)
# --------------------------------------------------------------------------

def class_moments(pop, label="s"):
    """(mu_+, mu_-, Delta, Sigma_within) for the chosen label, exact."""
    cache = getattr(pop, "_moment_cache", None)
    if cache is None:
        cache = pop._moment_cache = {}
    if label in cache:
        return cache[label]
    result = _class_moments_uncached(pop, label)
    cache[label] = result
    return result


def _class_moments_uncached(pop, label="s"):
    idx = 1 if label == "s" else 2
    mus, sigmas = {}, {}
    for c in (-1, 1):
        atoms = [a for a in pop.atoms if a[idx] == c]
        tot = sum((a[3] for a in atoms), F(0))
        mu = tuple(sum((a[3] * a[0][i] for a in atoms), F(0)) / tot
                   for i in range(pop.d))
        mus[c] = mu
        sigmas[c] = tuple(
            tuple(sum((a[3] * (a[0][i] - mu[i]) * (a[0][j] - mu[j])
                       for a in atoms), F(0)) / tot
                  for j in range(pop.d)) for i in range(pop.d))
    delta = vsub(mus[1], mus[-1])
    sigma = tuple(tuple((sigmas[1][i][j] + sigmas[-1][i][j]) / 2
                        for j in range(pop.d)) for i in range(pop.d))
    return mus[1], mus[-1], delta, sigma


def _lda_direction(delta, sigma, P=None):
    """LDA direction Sigma^{-1} delta; if the representation was edited
    by projector P, Sigma is singular on the removed directions, so
    regularise with the left nullspace of P (does not change scores on
    edited points)."""
    reg = sigma
    if P is not None:
        for u in left_nullspace(P):
            reg = mat_add(reg, outer(u, u))
    return solve_psd(reg, delta)


def probe_accuracy(pop, label="s", P=None):
    """Accuracy of the population LDA probe for ``label`` on ``pop``
    (already edited, if applicable).  Ties score 1/2.  Exact."""
    idx = 1 if label == "s" else 2
    mu_p, mu_m, delta, sigma = class_moments(pop, label)
    if norm2(delta) == 0:
        return F(1, 2)
    w = _lda_direction(delta, sigma, P)
    centre = vscale(F(1, 2), vadd(mu_p, mu_m))
    acc = F(0)
    for a in pop.atoms:
        score = dot(w, vsub(a[0], centre))
        if score == 0:
            acc += a[3] / 2
        elif (score > 0) == (a[idx] > 0):
            acc += a[3]
    return acc


def _edited_probe_accuracy(pop, P, label):
    idx = 1 if label == "s" else 2
    mu_p, mu_m, delta, sigma = class_moments(pop, label)
    d_res = mat_vec(P, delta)
    if norm2(d_res) == 0:
        return F(1, 2)
    sigma_res = mat_mat(mat_mat(P, sigma), transpose(P))
    w = _lda_direction(d_res, sigma_res, P)
    v = mat_vec(transpose(P), w)          # score w.(Px - P centre)
    centre = vscale(F(1, 2), vadd(mu_p, mu_m))
    acc = F(0)
    for a in pop.atoms:
        score = dot(v, vsub(a[0], centre))
        if score == 0:
            acc += a[3] / 2
        elif (score > 0) == (a[idx] > 0):
            acc += a[3]
    return acc


@lru_cache(maxsize=30000)
def leakage(pop, P):
    """Held-out leakage: LDA probe accuracy for s after edit P."""
    return _edited_probe_accuracy(pop, P, "s")


@lru_cache(maxsize=30000)
def task_accuracy(pop, P):
    """Retained-task accuracy: LDA probe for y after edit P."""
    return _edited_probe_accuracy(pop, P, "y")


def bayes_accuracy(pop, label="s"):
    """Bayes-optimal (nonlinear) probe accuracy on the atoms, exact."""
    idx = 1 if label == "s" else 2
    groups = {}
    for a in pop.atoms:
        groups.setdefault(a[0], [F(0), F(0)])
        groups[a[0]][0 if a[idx] > 0 else 1] += a[3]
    return sum((max(g) for g in groups.values()), F(0))


def optimal_linear_2d(pop, label="s"):
    """Best linear probe accuracy in d=2 by angular sweep over critical
    directions (float directions, exact weights/thresholds)."""
    idx = 1 if label == "s" else 2
    pts = [(float(a[0][0]), float(a[0][1]), a[idx], a[3]) for a in pop.atoms]
    crit = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dx, dy = pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]
            if dx or dy:
                from math import atan2
                crit.append(atan2(dx, -dy))  # w perpendicular to diff
    crit = sorted(set(crit))
    best = F(1, 2)
    for k in range(len(crit)):
        a0 = crit[k]
        a1 = crit[(k + 1) % len(crit)] + (2 * pi if k == len(crit) - 1 else 0)
        ang = (a0 + a1) / 2
        from math import cos, sin
        w = (cos(ang), sin(ang))
        proj = sorted((w[0] * x + w[1] * y, lab, wt) for x, y, lab, wt in pts)
        # thresholds between consecutive distinct projections, both signs
        suffix_pos = sum((wt for _, lab, wt in proj if lab > 0), F(0))
        suffix_neg = sum((wt for _, lab, wt in proj if lab < 0), F(0))
        pre_pos = pre_neg = F(0)
        i = 0
        while i < len(proj):
            best = max(best, pre_neg + suffix_pos, pre_pos + suffix_neg)
            j = i
            while j < len(proj) and proj[j][0] == proj[i][0]:
                if proj[j][1] > 0:
                    pre_pos += proj[j][2]
                    suffix_pos -= proj[j][2]
                else:
                    pre_neg += proj[j][2]
                    suffix_neg -= proj[j][2]
                j += 1
            i = j
        best = max(best, pre_neg + suffix_pos, pre_pos + suffix_neg)
    return best


@lru_cache(maxsize=30000)
def distortion(pop, P):
    """E||Px - x||^2 over the population, exact, via E[xx^T]."""
    cache = getattr(pop, "_second_moment", None)
    if cache is None:
        cache = tuple(
            tuple(sum((a[3] * a[0][i] * a[0][j] for a in pop.atoms), F(0))
                  for j in range(pop.d)) for i in range(pop.d))
        pop._second_moment = cache
    Q = mat_sub(identity(pop.d), P)
    M = mat_mat(mat_mat(Q, cache), transpose(Q))
    return sum((M[i][i] for i in range(pop.d)), F(0))


def variance_removed_fraction(pop, P):
    """Fraction of total population variance removed by edit P, exact."""
    mu = tuple(sum((a[3] * a[0][i] for a in pop.atoms), F(0))
               for i in range(pop.d))
    tot = sum((a[3] * norm2(vsub(a[0], mu)) for a in pop.atoms), F(0))
    ed = pop.edited(P)
    mu_e = tuple(sum((a[3] * a[0][i] for a in ed.atoms), F(0))
                 for i in range(pop.d))
    tot_e = sum((a[3] * norm2(vsub(a[0], mu_e)) for a in ed.atoms), F(0))
    return 1 - tot_e / tot


@lru_cache(maxsize=30000)
def separation2(pop, P):
    """Residual Mahalanobis separation squared
    Delta_P^T (P Sigma P^T)^+ Delta_P, exact (regularised inverse)."""
    _, _, delta, sigma = class_moments(pop, "s")
    d_res = mat_vec(P, delta)
    if norm2(d_res) == 0:
        return F(0)
    sigma_res = mat_mat(mat_mat(P, sigma), transpose(P))
    w = _lda_direction(d_res, sigma_res, P)
    return dot(d_res, w)


def phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


def plugin_leakage(pop, P):
    """Plug-in prediction Eq. (3): Phi( (1/2) sqrt(separation2) ), float."""
    return phi(0.5 * sqrt(float(separation2(pop, P))))


# --------------------------------------------------------------------------
# exact distribution of the fitting-sample mean difference
# --------------------------------------------------------------------------

def _class_values(pop, label="s"):
    idx = 1 if label == "s" else 2
    out = {}
    for c in (-1, 1):
        vals = {}
        for a in pop.atoms:
            if a[idx] == c:
                vals[a[0]] = vals.get(a[0], F(0)) + a[3]
        tot = sum(vals.values(), F(0))
        out[c] = [(x, w / tot) for x, w in vals.items()]
    return out


def _convolve_counts(steps, n, dim):
    """steps: list of (int tuple, int weight).  Returns dict sum->count
    for the sum of n iid steps (integer arithmetic only)."""
    dist = {tuple(0 for _ in range(dim)): 1}
    for _ in range(n):
        new = {}
        for ssum, c in dist.items():
            for step, w in steps:
                key = tuple(a + b for a, b in zip(ssum, step))
                new[key] = new.get(key, 0) + c * w
        dist = new
    return dist


def delta_hat_distribution(pop, n_per_class, label="s", groups=None):
    """Exact distribution of Delta_hat = mean_+ - mean_- over all iid
    balanced fitting samples with ``n_per_class`` examples per class.
    Returns list of (delta_hat, probability Fraction).  Built by integer
    convolution over pair differences; if ``groups`` partitions the
    coordinates into blocks across which the pair-difference law
    factorises (verified exactly), each block is convolved separately."""
    from math import gcd
    cache = getattr(pop, "_delta_dist_cache", None)
    if cache is None:
        cache = pop._delta_dist_cache = {}
    key = (n_per_class, label, groups)
    if key in cache:
        return cache[key]
    vals = _class_values(pop, label)
    pair = {}
    for xp, wp in vals[1]:
        for xm, wm in vals[-1]:
            d = vsub(xp, xm)
            pair[d] = pair.get(d, F(0)) + wp * wm
    den = 1
    for d in pair:
        for x in d:
            den = den * x.denominator // gcd(den, x.denominator)
    pden = 1
    for p in pair.values():
        pden = pden * p.denominator // gcd(pden, p.denominator)
    steps = [(tuple(int(x * den) for x in d), int(p * pden))
             for d, p in pair.items()]
    total_w = sum(w for _, w in steps)
    scale = den * n_per_class
    if groups is None:
        dist = _convolve_counts(steps, n_per_class, pop.d)
        result = [(tuple(F(x, scale) for x in ssum),
                   F(c, total_w ** n_per_class))
                  for ssum, c in dist.items()]
        cache[key] = result
        return result
    # verify factorisation of the one-pair law across groups
    marginals = []
    for g in groups:
        marg = {}
        for step, w in steps:
            key = tuple(step[i] for i in g)
            marg[key] = marg.get(key, 0) + w
        marginals.append(marg)
    for step, w in steps:
        prod_w = 1
        for g, marg in zip(groups, marginals):
            prod_w *= marg[tuple(step[i] for i in g)]
        if prod_w != w * total_w ** (len(groups) - 1):
            raise ValueError("pair law does not factorise over groups")
    group_dists = []
    for g, marg in zip(groups, marginals):
        gsteps = [(k, w) for k, w in marg.items()]
        group_dists.append(_convolve_counts(gsteps, n_per_class, len(g)))
    out = []
    denom = total_w ** (n_per_class * len(groups))
    # each group count already carries total_w^n normalisation in the
    # product; divide by total_w^(n*(len(groups)-1)) extra via denom fix:
    denom = total_w ** n_per_class
    combos = [({}, 1)]
    for g, gdist in zip(groups, group_dists):
        new = []
        for partial, c0 in combos:
            for key, c in gdist.items():
                merged = dict(partial)
                for i, val in zip(g, key):
                    merged[i] = val
                new.append((merged, c0 * c))
        combos = new
    # group counts each sum to total_w^n; the joint count is the product
    # divided by total_w^(n*(len(groups)-1))
    fix = total_w ** (n_per_class * (len(groups) - 1))
    for merged, c in combos:
        delta = tuple(F(merged[i], scale) for i in range(pop.d))
        out.append((delta, F(c, fix * denom)))
    cache[key] = out
    return out


def expected_over_fit(pop, n_per_class, metric, eraser):
    """E[metric(P)] over all balanced fitting samples, where
    P = eraser(delta_hat).  Exact if metric is exact."""
    total = None
    cache = {}
    for delta_hat, p in delta_hat_distribution(pop, n_per_class):
        if delta_hat not in cache:
            cache[delta_hat] = metric(eraser(delta_hat))
        val = cache[delta_hat]
        total = p * val if total is None else total + p * val
    return total


def expected_over_fit_multi(pop, n_per_class, metric, eraser, groups=None):
    """Like expected_over_fit but metric(P) returns a tuple; returns the
    tuple of exact expectations (float components stay float)."""
    totals = None
    cache = {}
    for delta_hat, p in delta_hat_distribution(pop, n_per_class,
                                               groups=groups):
        if delta_hat not in cache:
            cache[delta_hat] = metric(eraser(delta_hat))
        vals = cache[delta_hat]
        if totals is None:
            totals = [p * v for v in vals]
        else:
            totals = [t + p * v for t, v in zip(totals, vals)]
    return tuple(totals)


def eraser_mean_diff(delta_hat):
    return projector_mean_diff(delta_hat)


def total_covariance(pop):
    """Cov(X) over the whole population, exact (cached)."""
    cache = getattr(pop, "_total_cov", None)
    if cache is not None:
        return cache
    mu = tuple(sum((a[3] * a[0][i] for a in pop.atoms), F(0))
               for i in range(pop.d))
    cache = tuple(
        tuple(sum((a[3] * (a[0][i] - mu[i]) * (a[0][j] - mu[j])
                   for a in pop.atoms), F(0)) for j in range(pop.d))
        for i in range(pop.d))
    pop._total_cov = cache
    return cache


def eraser_leace_oracle_sigma(pop, shrink=F(0)):
    sigma = total_covariance(pop)
    return lambda delta_hat: projector_leace(delta_hat, sigma, shrink)


# --------------------------------------------------------------------------
# sample covariance (for LEACE fitted fully on the sample, small n)
# --------------------------------------------------------------------------

def compositions(k, n):
    """All count vectors of n indistinguishable draws over k values."""
    if k == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in compositions(k - 1, n - first):
            yield (first,) + rest


def _multinomial_prob(counts, probs):
    n = sum(counts)
    coeff = 1
    rem = n
    for c in counts:
        coeff *= comb(rem, c)
        rem -= c
    p = F(coeff)
    for c, q in zip(counts, probs):
        p *= q ** c
    return p


def sample_moments_distribution(pop, n_per_class):
    """Exact joint distribution of (Delta_hat, Sigma_hat) over balanced
    fitting samples (Sigma_hat = pooled within-class covariance with
    denominator n_per_class, as in LEACE implementations).  Small n only.
    Returns list of ((delta_hat, sigma_hat), probability)."""
    cache = getattr(pop, "_sample_moments_cache", None)
    if cache is None:
        cache = pop._sample_moments_cache = {}
    if n_per_class in cache:
        return cache[n_per_class]
    vals = _class_values(pop, "s")
    per_class = {}
    for c in (-1, 1):
        xs = [x for x, _ in vals[c]]
        ps = [p for _, p in vals[c]]
        entries = []
        for counts in compositions(len(xs), n_per_class):
            mu = tuple(sum((counts[i] * xs[i][j] for i in range(len(xs))),
                           F(0)) / n_per_class for j in range(pop.d))
            sigma = tuple(
                tuple(sum((counts[i] * (xs[i][a] - mu[a]) * (xs[i][b] - mu[b])
                           for i in range(len(xs))), F(0)) / n_per_class
                      for b in range(pop.d)) for a in range(pop.d))
            entries.append((mu, sigma, _multinomial_prob(counts, ps)))
        per_class[c] = entries
    out = {}
    for mu_p, sig_p, p_p in per_class[1]:
        for mu_m, sig_m, p_m in per_class[-1]:
            delta = vsub(mu_p, mu_m)
            sigma = tuple(tuple((sig_p[i][j] + sig_m[i][j]) / 2
                                for j in range(pop.d)) for i in range(pop.d))
            key = (delta, sigma)
            out[key] = out.get(key, F(0)) + p_p * p_m
    result = list(out.items())
    cache[n_per_class] = result
    return result


def expected_leace_sample_sigma(pop, n_per_class, metric, shrink=F(0)):
    total = None
    for (delta_hat, sigma_hat), p in sample_moments_distribution(
            pop, n_per_class):
        # Sigma_hat can be singular at tiny n; shrinkage regularises it,
        # exactly as in the paper (1e-2 towards scaled identity).  With
        # shrink=0 singular samples fall back to mean-difference.
        try:
            P = projector_leace(delta_hat, sigma_hat, shrink)
        except StopIteration:
            P = projector_mean_diff(delta_hat)
        val = metric(P)
        total = p * val if total is None else total + p * val
    return total


# --------------------------------------------------------------------------
# in-sample protocol (exact enumeration, insample_pop)
# --------------------------------------------------------------------------

def _half_samples_int(pop, m_per_class):
    """All balanced half-samples in scaled integer coordinates.
    Returns list of (pts_m, pts_p, delta_num, centre_sum, prob) where
    pts are integer point tuples (coordinates times L), delta_num =
    sum_p - sum_m (proportional to Delta_half), centre_sum = sum of all
    points in the half."""
    from math import gcd
    vals = _class_values(pop, "s")
    L = 1
    for c in (-1, 1):
        for x, _ in vals[c]:
            for coord in x:
                L = L * coord.denominator // gcd(L, coord.denominator)
    per_class = {}
    for c in (-1, 1):
        xs = [tuple(int(coord * L) for coord in x) for x, _ in vals[c]]
        ps = [p for _, p in vals[c]]
        entries = []
        for counts in compositions(len(xs), m_per_class):
            pts = []
            for i, cnt in enumerate(counts):
                pts.extend([xs[i]] * cnt)
            entries.append((tuple(pts), _multinomial_prob(counts, ps)))
        per_class[c] = entries
    halves = []
    for pts_m, p_m in per_class[-1]:
        sum_m = tuple(sum(p[j] for p in pts_m) for j in range(pop.d))
        for pts_p, p_p in per_class[1]:
            sum_p = tuple(sum(p[j] for p in pts_p) for j in range(pop.d))
            delta_num = tuple(a - b for a, b in zip(sum_p, sum_m))
            centre_sum = tuple(a + b for a, b in zip(sum_p, sum_m))
            halves.append((pts_m, pts_p, delta_num, centre_sum, p_m * p_p))
    return halves


def _int_dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def in_sample_leakage(pop, m_per_class, eraser="mean_diff", fixed_P=None):
    """Exact expected in-sample leakage: eraser fitted on the pooled
    halves A+B, mean-difference probe trained on edited A, tested on
    edited B.  ``eraser`` in {"mean_diff", "leace_oracle", "inlp1",
    "inlp2"} or a fixed projector (trimming-style edit not fitted to
    the pool).  All sign decisions are exact integer arithmetic; the
    identity P Delta_A = -P Delta_B holds for every pair of halves
    whenever P Delta_pool = 0."""
    from math import gcd
    sigma = total_covariance(pop)
    sigma_within = class_moments(pop, "s")[3]
    sigma_inv = inverse(sigma)
    halves = _half_samples_int(pop, m_per_class)
    m = m_per_class
    # integer scaling for v = Sigma^{-1} p
    vden = 1
    for row in sigma_inv:
        for x in row:
            vden = vden * x.denominator // gcd(vden, x.denominator)
    sigma_inv_int = [[int(x * vden) for x in row] for row in sigma_inv]
    fixed_M = None
    if fixed_P is not None:
        PtP = mat_mat(transpose(fixed_P), fixed_P)
        mden = 1
        for row in PtP:
            for x in row:
                mden = mden * x.denominator // gcd(mden, x.denominator)
        fixed_M = [[int(x * mden) for x in row] for row in PtP]
    inlp2_cache = {}
    total = F(0)
    for pts_a_m, pts_a_p, a, centre_a, p_a in halves:
        for pts_b_m, pts_b_p, b, centre_b, p_b in halves:
            p = tuple(x + y for x, y in zip(a, b))  # pooled Delta num
            if fixed_M is not None:
                U = tuple(_int_dot(row, a) for row in fixed_M)
            elif eraser == "mean_diff":
                pp = _int_dot(p, p)
                if pp == 0:
                    U = a
                else:
                    pa = _int_dot(p, a)
                    U = tuple(pp * x - pa * y for x, y in zip(a, p))
            elif eraser in ("leace_oracle", "inlp1"):
                v = tuple(_int_dot(row, p) for row in sigma_inv_int)
                if eraser == "inlp1":
                    vv = _int_dot(v, v)
                    if vv == 0:
                        U = a
                    else:
                        va = _int_dot(v, a)
                        U = tuple(vv * x - va * y for x, y in zip(a, v))
                else:
                    q = _int_dot(v, p)
                    if q == 0:
                        U = a
                    else:
                        va = _int_dot(v, a)
                        W1 = tuple(q * x - va * y for x, y in zip(a, p))
                        t = q * _int_dot(p, a) - _int_dot(p, p) * va
                        U = tuple(q * x - t * y for x, y in zip(W1, v))
            elif eraser == "inlp2":
                if p not in inlp2_cache:
                    delta_pool = tuple(F(x) for x in p)
                    P, _ = inlp_projector(delta_pool, sigma_within, 2)
                    PtP = mat_mat(transpose(P), P)
                    mden = 1
                    for row in PtP:
                        for x in row:
                            mden = (mden * x.denominator
                                    // gcd(mden, x.denominator))
                    inlp2_cache[p] = [[int(x * mden) for x in row]
                                      for row in PtP]
                M = inlp2_cache[p]
                U = tuple(_int_dot(row, a) for row in M)
            else:
                raise ValueError(eraser)
            if all(x == 0 for x in U):
                acc = F(1, 2)
            else:
                correct = F(0)
                for pts, lab in ((pts_b_m, -1), (pts_b_p, 1)):
                    for x in pts:
                        score = _int_dot(
                            U, tuple(2 * m * xi - ci
                                     for xi, ci in zip(x, centre_a)))
                        if score == 0:
                            correct += F(1, 2)
                        elif (score > 0) == (lab > 0):
                            correct += 1
                acc = correct / (2 * m)
            total += p_a * p_b * acc
    return total


def held_out_probe_leakage(pop, n_fit_per_class, m_probe_per_class,
                           eraser="mean_diff"):
    """Exact expected leakage when the eraser is fitted on n examples per
    class and the probe direction is estimated from a separate probe
    sample of m per class (threshold at the population centre): the
    finite-probe effect behind the plug-in overestimate in Eq. (3)."""
    _, _, delta, sigma = class_moments(pop, "s")
    mu = tuple(sum((a[3] * a[0][i] for a in pop.atoms), F(0))
               for i in range(pop.d))
    fit_dist = delta_hat_distribution(pop, n_fit_per_class)
    probe_dist = delta_hat_distribution(pop, m_probe_per_class)
    total = F(0)
    for delta_hat, p_fit in fit_dist:
        P = (projector_mean_diff(delta_hat) if eraser == "mean_diff"
             else projector_leace(delta_hat, sigma))
        edited = pop.edited(P)
        for delta_probe, p_probe in probe_dist:
            w = mat_vec(P, delta_probe)
            if norm2(w) == 0:
                acc = F(1, 2)
            else:
                centre_e = mat_vec(P, mu)
                acc = F(0)
                for a in edited.atoms:
                    score = dot(w, vsub(a[0], centre_e))
                    if score == 0:
                        acc += a[3] / 2
                    elif (score > 0) == (a[1] > 0):
                        acc += a[3]
            total += p_fit * p_probe * acc
    return total


# --------------------------------------------------------------------------
# dictionary edits: trimming, atom span, hybrid, controls
# --------------------------------------------------------------------------

def rank_atoms(delta_hat, ez):
    """Trimming/span ranking score |w . d_i| E[z_i] with w = delta_hat
    (probe-direction analogue), descending; ties by index."""
    scores = [abs(dot(delta_hat, d)) * e for d, e in zip(DECODER, ez)]
    return sorted(range(len(DECODER)), key=lambda i: (-scores[i], i)), scores


def label_free_ranking(pop, ez):
    """Unlabelled ranking: E[z_i] * E|d_i . (x - mu)| over the population."""
    mu = tuple(sum((a[3] * a[0][i] for a in pop.atoms), F(0))
               for i in range(pop.d))
    scores = []
    for d, e in zip(DECODER, ez):
        scores.append(e * sum((a[3] * abs(dot(d, vsub(a[0], mu)))
                               for a in pop.atoms), F(0)))
    return sorted(range(len(DECODER)), key=lambda i: (-scores[i], i)), scores


def trimmed_pop(pop, selected):
    """SAE trimming: x -> x - sum_{i in selected} z_i d_i, exact."""
    atoms = []
    for (x, s, y, w, z) in pop.atoms:
        xe = x
        for i in selected:
            xe = vsub(xe, vscale(z[i], DECODER[i]))
        atoms.append((xe, s, y, w, z))
    return Pop(atoms)


def span_projector_for(selected, basis=DECODER):
    return projector_span([basis[i] for i in selected], dim=len(basis[0]))


def hybrid_projector(pop, delta_hat, selected):
    """Atom-span projection followed by LEACE fitted on the projected
    fitting sample (population covariance analogue)."""
    P_span = span_projector_for(selected)
    sigma = total_covariance(pop)
    delta2 = mat_vec(P_span, delta_hat)
    sigma2 = mat_mat(mat_mat(P_span, sigma), transpose(P_span))
    # regularise sigma2 on the span directions for the LEACE solve
    reg = sigma2
    for u in left_nullspace(P_span):
        reg = mat_add(reg, outer(u, u))
    P2 = projector_leace(delta2, reg)
    return mat_mat(P2, P_span)


def expected_dictionary_edit(pop, n_per_class, k, ez, edit):
    """Expected leakage/task accuracy over fitting samples for a
    dictionary edit whose atom selection is ranked with n labels.
    edit in {"trim", "span", "hybrid", "encoder_span"}; returns
    (leakage, task_accuracy) exact Fractions."""
    leak = task = F(0)
    cache = {}
    groups = ((0, 1), (2, 3)) if pop.d == 4 else None
    for delta_hat, p in delta_hat_distribution(pop, n_per_class,
                                               groups=groups):
        ranking, _ = rank_atoms(delta_hat, ez)
        selected = tuple(sorted(ranking[:k]))
        key = (selected, delta_hat if edit == "hybrid" else None)
        if key not in cache:
            if edit == "trim":
                tp = trimmed_pop(pop, selected)
                cache[key] = (probe_accuracy(tp, "s"),
                              probe_accuracy(tp, "y"))
            elif edit == "span":
                P = span_projector_for(selected)
                cache[key] = (leakage(pop, P), task_accuracy(pop, P))
            elif edit == "encoder_span":
                P = span_projector_for(selected, ENCODER)
                cache[key] = (leakage(pop, P), task_accuracy(pop, P))
            elif edit == "hybrid":
                P = hybrid_projector(pop, delta_hat, selected)
                cache[key] = (leakage(pop, P), task_accuracy(pop, P))
            else:
                raise ValueError(edit)
        lk, ta = cache[key]
        leak += p * lk
        task += p * ta
    return leak, task


def selection_probabilities(pop, n_per_class, k, ez):
    """Exact distribution of the selected top-k atom set."""
    out = {}
    groups = ((0, 1), (2, 3)) if pop.d == 4 else None
    for delta_hat, p in delta_hat_distribution(pop, n_per_class,
                                               groups=groups):
        ranking, _ = rank_atoms(delta_hat, ez)
        selected = tuple(sorted(ranking[:k]))
        out[selected] = out.get(selected, F(0)) + p
    return out


def per_token_trimming(tokens, encoder, decoder):
    """Eq. (1): per-token trimming of a token list vs pooled trimming.
    z_t = ReLU(encoder . x_t).  Returns (per_token_mean, pooled,
    exact_from_zbar) edited mean vectors."""
    T = len(tokens)
    d = len(tokens[0])
    xbar = tuple(sum((t[i] for t in tokens), F(0)) / T for i in range(d))
    zs = [max(F(0), dot(encoder, t)) for t in tokens]
    zbar = sum(zs, F(0)) / T
    per_token = tuple(sum((vsub(tokens[t], vscale(zs[t], decoder))[i]
                           for t in range(T)), F(0)) / T for i in range(d))
    from_zbar = vsub(xbar, vscale(zbar, decoder))
    pooled = vsub(xbar, vscale(max(F(0), dot(encoder, xbar)), decoder))
    return per_token, pooled, from_zbar


# --------------------------------------------------------------------------
# debiasing outcome (OOD) vs erasure
# --------------------------------------------------------------------------

def ood_accuracy(pop, P, rho):
    """Profession classifier trained on edited representations with
    P(s = y) = rho (LDA on the reweighted population), tested on the
    balanced edited population and on the swapped (s = -y) population.
    Returns (balanced, swapped) exact accuracies."""
    cache = getattr(pop, "_ood_moments_cache", None)
    if cache is None:
        cache = pop._ood_moments_cache = {}
    if rho not in cache:
        train = pop.reweighted(lambda s, y: rho if s == y else 1 - rho)
        cache[rho] = class_moments(train, "y")
    mu_p, mu_m, delta, sigma = cache[rho]
    d_res = mat_vec(P, delta)
    if norm2(d_res) == 0:
        return F(1, 2), F(1, 2)
    sigma_res = mat_mat(mat_mat(P, sigma), transpose(P))
    w = _lda_direction(d_res, sigma_res, P)
    v = mat_vec(transpose(P), w)
    centre = vscale(F(1, 2), vadd(mu_p, mu_m))
    bal = swap = F(0)
    swap_tot = F(0)
    for a in pop.atoms:
        score = dot(v, vsub(a[0], centre))
        correct = F(1, 2) if score == 0 else (
            F(1) if (score > 0) == (a[2] > 0) else F(0))
        bal += a[3] * correct
        if a[1] == -a[2]:
            swap += a[3] * correct
            swap_tot += a[3]
    return bal, swap / swap_tot


# --------------------------------------------------------------------------
# Gaussian Monte Carlo (float): dimension / sample-size scaling
# --------------------------------------------------------------------------

def mc_gaussian_leakage(d, delta_norm, n_total, reps=4000, seed=0):
    """Isotropic Gaussian analogue: Delta = delta_norm * e1, within-class
    covariance I, mean-difference eraser fitted on n_total balanced
    examples.  Population Bayes leakage after the edit is
    Phi(||P Delta|| / 2).  Returns (mean leakage, mean residual norm)."""
    rng = random.Random(seed)
    sd = sqrt(4.0 / n_total)  # Var of each Delta_hat coordinate
    tot_leak = tot_res = 0.0
    for _ in range(reps):
        dh = [delta_norm + rng.gauss(0, sd)] + [rng.gauss(0, sd)
                                                for _ in range(d - 1)]
        n2 = sum(x * x for x in dh)
        # ||P Delta||^2 = ||Delta||^2 - (Delta . dh)^2 / ||dh||^2
        res2 = delta_norm ** 2 - (delta_norm * dh[0]) ** 2 / n2
        res = sqrt(max(res2, 0.0))
        tot_res += res
        tot_leak += phi(res / 2)
    return tot_leak / reps, tot_res / reps


def gaussian_residual_approx(d, delta_norm, n_total):
    """First-order angle approximation
    E||P Delta||^2 ~ ||Delta||^2 (d-1)(4/n) / (||Delta||^2 + d(4/n))."""
    e = 4.0 / n_total
    return delta_norm ** 2 * (d - 1) * e / (delta_norm ** 2 + d * e)


def spearman(xs, ys):
    """Spearman rank correlation (float), average ranks for ties."""
    def ranks(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0
