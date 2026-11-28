"""The numerical check of the companion note (its Table 1): one chi-square test for each of nine cases. Writes
check_note_output.txt.

It checks the forward step with drift (Algorithm 6), the two-sided forward step (Proposition 3.1) and the signed
skeletons of Algorithm 5 (Corollary 3.1), with and without radial drift. Each case draws a fixed number
of samples, sorts them into cells and compares the counts with the cell probabilities of the exact law, computed by
quadrature. The cells are quantiles of a pilot run with another seed; an atom is a cell of its own. Run from this
folder: python check_note.py.
"""
import math, os, sys, time
import numpy as np
from scipy import integrate
from scipy.stats import chi2, kstest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'code'))
from sticky_bridge import G, h, pA
import sticky_note as sn

INF = math.inf
LIM = 40.0
OUT, RESULTS = [], []


def say(line=''):
    print(line, flush=True); OUT.append(line)


# cells and the chi-square test
class Edge:
    """An edge of a cell: v lies at or below the edge when v <= value (v < value if strict)."""

    def __init__(self, value, strict=False):
        self.value, self.strict = value, strict

    def holds(self, v):
        return v < self.value if self.strict else v <= self.value


def bin_index(v, edges):
    for i, e in enumerate(edges):
        if e.holds(v):
            return i
    raise ValueError(f'value {v} above the last edge')


def cell_probs_1d(F, edges):
    return np.diff(np.concatenate([[0.0], [F(e) for e in edges]]))


def cell_probs_2d(F, yedges, redges):
    """Rectangle probabilities from the joint distribution function F, by inclusion and exclusion."""
    cache = {}

    def Fc(i, j):
        if i < 0 or j < 0:
            return 0.0
        if (i, j) not in cache:
            cache[(i, j)] = F(yedges[i], redges[j])
        return cache[(i, j)]
    P = np.empty((len(yedges), len(redges)))
    for i in range(len(yedges)):
        for j in range(len(redges)):
            P[i, j] = Fc(i, j) - Fc(i - 1, j) - Fc(i, j - 1) + Fc(i - 1, j - 1)
    return P


def chisq(counts, probs, n, min_expected=5.0):
    """Chi-square statistic, degrees of freedom and p-value; cells with small expected counts are merged."""
    counts = np.asarray(counts, float).ravel(); probs = np.asarray(probs, float).ravel()
    probs = np.where(np.abs(probs) < 1e-13, 0.0, probs)
    if np.any((probs == 0.0) & (counts > 0)):
        return math.inf, 0, 0.0
    keep = probs > 0
    counts, probs = counts[keep], probs[keep]
    small = n * probs < min_expected
    if small.sum() > 0:
        counts = np.concatenate([counts[~small], [counts[small].sum()]])
        probs = np.concatenate([probs[~small], [probs[small].sum()]])
    exp = n * probs
    x2 = float(np.sum((counts - exp) ** 2 / exp))
    df = len(probs) - 1
    return x2, df, float(chi2.sf(x2, df))


def record(block, label, n, x2, df, p):
    RESULTS.append((block, p))
    flag = '' if p > 1e-3 else '   <-- CHECK'
    say(f'    {label:<62s} n {n:>6d}  cells {df + 1:>2d}  X2 {x2:7.2f}  p {p:.3f}{flag}')


def test_1d(block, label, Vs, edges, F):
    C = np.zeros(len(edges))
    for v in Vs:
        C[bin_index(v, edges)] += 1
    record(block, label, len(Vs), *chisq(C, cell_probs_1d(F, edges), len(Vs)))


def test_2d(block, label, Ys, Ls, yedges, redges, F):
    P = cell_probs_2d(F, yedges, redges)
    C = np.zeros_like(P)
    for yv, lv in zip(Ys, Ls):
        C[bin_index(yv, yedges), bin_index(lv, redges)] += 1
    record(block, label, len(Ys), *chisq(C, P, len(Ys)))


def test_counts(block, label, counts, probs):
    n = int(np.sum(counts))
    record(block, label, n, *chisq(counts, probs, n))


def quantile_edges(sample, qs):
    s = np.asarray(sample)
    return [float(np.quantile(s, q)) for q in qs] if len(s) else []


def pos_edges(sample, qs=(1 / 3, 2 / 3)):
    """The atom at 0, quantiles of the positive values, and +infinity."""
    s = np.asarray(sample)
    return [Edge(0.0)] + [Edge(q) for q in quantile_edges(s[s > 0], qs)] + [Edge(INF)]


def signed_edges(sample):
    """The median of the negative values, the atom at 0, the median of the positive values, and +infinity."""
    s = np.asarray(sample)
    return ([Edge(q) for q in quantile_edges(s[s < 0], (0.5,))] + [Edge(0.0, strict=True), Edge(0.0)]
            + [Edge(q) for q in quantile_edges(s[s > 0], (0.5,))] + [Edge(INF)])


# exact laws, by quadrature
def drift_kernel_cdf(x, s, mu, al, y0, r0):
    """P^alpha_x{Y_s <= y0, L_s <= r0} from Corollary 4.1."""
    p0 = integrate.quad(lambda y: G(y - x - al * s, s) - math.exp(-2 * al * x) * G(y + x - al * s, s), 0.0, y0)[0]

    def dens(r):
        c, t = x + r, s - mu * r
        pos = integrate.quad(lambda y: 2 * (c + y) / t * G(c + y - al * t, t) * math.exp(-2 * al * c), 0.0, y0)[0]
        return mu * c / t * G(c + al * t, t) + pos
    return p0 + integrate.quad(dens, 0.0, min(r0, s / mu), limit=200)[0]


def p2(z, a, s, x, mu):
    """Density of (Y^pm_s, L_s) from the signed x (Proposition 3.1), with respect to (delta_0 + dz)(delta_0 + da)."""
    if s <= 0:
        return 0.0
    if a == 0.0:
        return pA(abs(z), s, abs(x)) if (z != 0.0 and x * z > 0) else 0.0
    t = s - mu * a
    if t <= 0:
        return 0.0
    return h(abs(x) + abs(z) + a, t) if z != 0.0 else mu * h(abs(x) + a, t)


def kernel2_F(x, s, mu):
    """F(ye, re) = P{Y^pm_s <= y0 (< y0 if strict), L_s <= r0}."""
    def pos(a, lo, hi):
        return integrate.quad(lambda z: p2(z, a, s, x, mu), lo, hi, limit=200)[0] if hi > lo else 0.0

    def F(ye, re):
        y0, r0 = ye.value, re.value
        hi = min(y0, LIM)
        with_atom = y0 > 0 or (y0 == 0 and not ye.strict)

        def upto(a):
            return pos(a, -LIM, min(hi, 0.0)) + (pos(a, 0.0, hi) if hi > 0 else 0.0)
        val = upto(0.0)
        if r0 > 0:
            val += integrate.quad(lambda a: upto(a) + (p2(0.0, a, s, x, mu) if with_atom else 0.0),
                                  0.0, min(r0, s / mu), limit=200)[0]
        return val
    return F


def bridge2_probs(x, y, r, T, s, mu):
    """P{Y^pm_s = 0} and P{Y^pm_s > 0} under the two-sided bridge from x to (y, r), for r > 0 (Chapman-Kolmogorov)."""
    den, u = p2(y, r, T, x, mu), T - s
    pz = integrate.quad(lambda a: p2(0.0, a, s, x, mu) * p2(y, r - a, u, 0.0, mu), 0.0, r, limit=200)[0]
    between = integrate.quad(lambda a: integrate.quad(lambda z: p2(z, a, s, x, mu) * p2(y, r - a, u, z, mu),
                                                      0.0, LIM, limit=200)[0], 0.0, r, limit=200)[0]
    at0 = integrate.quad(lambda z: p2(z, 0.0, s, x, mu) * p2(y, r, u, z, mu), 0.0, LIM, limit=200)[0]
    atr = integrate.quad(lambda z: p2(z, r, s, x, mu) * p2(y, 0.0, u, z, mu), 0.0, LIM, limit=200)[0]
    return pz / den, (between + at0 + atr) / den


# the cases
def block_drift():
    say('1. Algorithm 6, the forward step with drift (Proposition 4.5)')
    n = 100_000
    rng = np.random.default_rng(20261119); pilot = np.random.default_rng(20261119 + 1000)
    for (x, s, mu, al) in [(0.4, 1.0, 0.7, 0.9), (0.3, 1.5, 2.0, -1.3), (0.2, 2.0, 0.5, 3.0), (0.0, 1.0, 1.0, 1.5)]:
        P = np.array([sn.forward_drift(pilot, x, s, mu, al) for _ in range(n // 10)])
        S = np.array([sn.forward_drift(rng, x, s, mu, al) for _ in range(n)])
        test_2d('Algorithm 6', f'(Y_s, L_s): x={x} s={s} mu={mu} alpha={al}', S[:, 0], S[:, 1],
                pos_edges(P[:, 0]), pos_edges(P[:, 1]), lambda a, c: drift_kernel_cdf(x, s, mu, al, a.value, c.value))


def block_two_sided():
    say('2. The two-sided forward step (Proposition 3.1)')
    n = 100_000
    rng = np.random.default_rng(20261120); pilot = np.random.default_rng(20261120 + 1000)
    for (x, s, mu) in [(0.3, 1.0, 0.8)]:
        P = np.array([sn.forward_two_sided(pilot, x, s, mu) for _ in range(n // 10)])
        S = np.array([sn.forward_two_sided(rng, x, s, mu) for _ in range(n)])
        test_2d('Two-sided forward step', f'(Y_s, L_s): x={x} s={s} mu={mu}', S[:, 0], S[:, 1],
                signed_edges(P[:, 0]), pos_edges(P[:, 1], (0.5,)), kernel2_F(x, s, mu))


def block_signed():
    say('3. Signed skeletons, Algorithm 5 (Corollary 3.1), and radial drift (Section 4.2)')
    b, n = 'Algorithm 5', 20_000
    rng = np.random.default_rng(20261121); pilot = np.random.default_rng(20261121 + 1000)
    x, y, r, T, mu, s = 0.3, -0.5, 0.4, 1.0, 0.8, 0.45
    pz, pp = bridge2_probs(x, y, r, T, s, mu)
    for name, pre in [('s alone', []), ('0.5, 0.2, 0.8, 0.35, then s', [0.5, 0.2, 0.8, 0.35])]:
        c = np.zeros(3)
        for _ in range(n):
            R = sn.SignedSkeleton.bridge(rng, x, y, r, T, mu)
            for v in pre:
                R.query(rng, v)
            yv = R.query(rng, s)[0]
            c[0 if yv < 0 else (1 if yv == 0 else 2)] += 1
        test_counts(b, f'bridge x={x} y={y} r={r}, sign of Y_{s}: {name}', c, [1 - pz - pp, pz, pp])
    x0, mu0 = -0.4, 0.7
    P = np.array([sn.forward_two_sided(pilot, x0, 1.0, mu0) for _ in range(n // 10)])
    S = np.empty((n, 2))
    for i in range(n):
        R = sn.SignedSkeleton.start(x0, mu0)
        R.query(rng, 2.0)
        S[i] = R.query(rng, 1.0)
    test_2d(b, f'from x={x0}, mu={mu0}: queries at 2.0, then 1.0', S[:, 0], S[:, 1],
            signed_edges(P[:, 0]), pos_edges(P[:, 1], (0.5,)), kernel2_F(x0, 1.0, mu0))
    # The run behind the note's table also checked an extension that the note does not treat (the same drift on
    # both sides) at this point. The generator continues from the state that run left, so that the next case
    # reproduces the table.
    rng.bit_generator.state = {'bit_generator': 'PCG64', 'state': {'state': 95505696335710006768781521212346769108,
                               'inc': 250840921127099092103077693568286424819}, 'has_uint32': 0, 'uinteger': 0}
    al = 0.9
    c = np.zeros(3)
    for _ in range(n):
        R = sn.SignedSkeleton.start(x0, mu0, al)
        R.query(rng, 2.0)
        yv = R.query(rng, 1.0)[0]
        c[0 if yv < 0 else (1 if yv == 0 else 2)] += 1
    ax = abs(x0)
    l0 = 1.0 - sn.drift_tail(0.0, ax, 1.0, mu0, al)
    p0 = integrate.quad(lambda q: mu0 * (ax + q) / (1.0 - mu0 * q) * G(ax + q + al * (1.0 - mu0 * q), 1.0 - mu0 * q),
                        0.0, 1.0 / mu0, limit=200)[0]
    pneg = l0 + 0.5 * (1.0 - l0 - p0)
    test_counts(b, f'radial drift alpha={al} from x={x0}, mu={mu0}: sign of Y_1', c, [pneg, p0, 1 - pneg - p0])


if __name__ == '__main__':
    t0 = time.time()
    say('Numerical check of the companion note: one chi-square test per case')
    say(f'numpy {np.__version__}, Python {sys.version.split()[0]}; seeds 20261119-20261121, pilot runs +1000')
    say()
    for blk in (block_drift, block_two_sided, block_signed):
        blk(); say()
    ps = np.array([p for _, p in RESULTS])
    say(f'{len(ps)} cases; smallest p-value {ps.min():.3f}; {np.sum(ps < 0.05)} below 0.05; Kolmogorov-Smirnov test of '
        f'the p-values against the uniform law: p {kstest(ps, "uniform").pvalue:.3f}')
    say('  by sampler (cases, smallest p-value):')
    for blk in dict.fromkeys(b for b, _ in RESULTS):
        q = [p for b, p in RESULTS if b == blk]
        say(f'    {blk:<24s} {len(q):>2d}   {min(q):.3f}')
    say(f'Run time {time.time() - t0:.0f} s')
    with open(os.path.join(HERE, 'check_note_output.txt'), 'w') as f:
        f.write('\n'.join(OUT) + '\n')
