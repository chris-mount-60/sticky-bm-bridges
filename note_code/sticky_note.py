"""Exact samplers of the companion note: Algorithms 4-6, for bridges given the positions alone, two-sided sticky
Brownian motion and constant drift.

The samplers of the paper, Algorithms 1-3, are in sticky_bridge.py, and this module builds on them. The arguments use
the symbols of the note: x and y for positions, r for a local time, s and T for times, mu for the stickiness and alpha
for the drift. Every sampler takes a numpy Generator rng.
"""
import bisect
import math
from scipy.special import ndtr, erfcx, log_ndtr

from sticky_bridge import SQRT2, G, _bisect, forward, Skeleton


def _atom_prob(v, K):
    """expm1(v) / (expm1(v) + K) for v >= 0 and K > 0, without overflow."""
    if v <= 1.0:
        e = math.expm1(v)
        return e / (e + K)
    return 1.0 / (1.0 + K * math.exp(-v) / -math.expm1(-v))


# Section 2: bridges given the positions alone
def local_time_given_positions(rng, x, y, T, mu):
    """Algorithm 4: L_T given Y_0 = x and Y_T = y (Proposition 2.1, Lemma 2.1, Corollary 2.1)."""
    b = x + y + 2.0 * T / mu
    q0 = b / math.sqrt(T)
    if x > 0.0 and y > 0.0:
        if rng.random() <= _atom_prob(2.0 * x * y / T, 2.0 * math.sqrt(2.0 * math.pi * T) / mu * erfcx(q0 / SQRT2)):
            return 0.0
    gam = 2.0 / (math.sqrt(q0 * q0 + 4.0) + q0)
    lam = q0 + gam
    while True:
        w = rng.exponential() / lam
        if rng.random() <= math.exp(-0.5 * (w - gam) ** 2):
            break
    Q = q0 + w
    V = w * (w + 2.0 * q0)
    return 2.0 * T * V / (mu * (Q * math.sqrt(V + (x + y) ** 2 / T) + V + (x + y) * b / T))


def bridge_given_positions(rng, x, y, T, mu):
    """Corollary 2.1: the completed skeleton of the bridge from x to y over [0, T], for Algorithm 3."""
    return Skeleton.bridge(rng, x, y, local_time_given_positions(rng, x, y, T, mu), T, mu)


def local_time_given_positions_drift(rng, x, y, T, mu, alpha, rtol=1e-14, maxit=2200):
    """L_T given Y_0 = x and Y_T = y under the drift alpha, by inversion (Proposition 4.2)."""
    gamma = abs(alpha - 1.0 / mu)
    b = x + y + T / mu

    def psi(t):
        """exp(b^2/2t + gamma^2 t/2) K(t), written with erfcx."""
        q = b / math.sqrt(t)
        if mu * gamma < 1e-6:  # the limit as gamma -> 0
            return 2.0 * erfcx(q / SQRT2) + 2.0 * math.sqrt(t) / mu * (q * erfcx(q / SQRT2) - math.sqrt(2.0 / math.pi))
        qp, qm = q + gamma * math.sqrt(t), q - gamma * math.sqrt(t)
        k = 1.0 / (mu * gamma)
        return (1.0 + k) * erfcx(qp / SQRT2) + (1.0 - k) * erfcx(qm / SQRT2)

    def logK(r):
        t = T - mu * r
        return -b * b / (2.0 * t) - gamma * gamma * t / 2.0 + math.log(psi(t))

    if x > 0.0 and y > 0.0:
        if rng.random() <= _atom_prob(2.0 * x * y / T, math.sqrt(2.0 * math.pi * T) / mu * psi(T)):
            return 0.0
    logU = math.log(rng.random())
    lk0 = logK(0.0)
    return _bisect(lambda q: q >= T / mu or logK(q) - lk0 >= logU, 0.0, T / mu,
                   lambda lo, hi: min(lo, (T - mu * hi) / mu), rtol, maxit)


# Section 4.2: the forward step with drift
def passage_tail(c, t, alpha):
    """P{a Brownian motion with drift -alpha from 0 reaches c by time t}, for c > 0."""
    st = math.sqrt(t)
    first = ndtr(-(c + alpha * t) / st)
    zm = (c - alpha * t) / st
    if zm >= 0.0:  # no overflow
        second = 0.5 * erfcx(zm / SQRT2) * math.exp(-(c + alpha * t) ** 2 / (2.0 * t))
    else:
        second = math.exp(-2.0 * alpha * c) * ndtr(-zm)
    return first + second


def drift_tail(r, x, s, mu, alpha):
    """P^alpha_x{L_s >= r} (Proposition 4.3); at r = 0 it is P^alpha_x{L_s > 0}."""
    return passage_tail(x + r, s - mu * r, alpha)


def drift_position(rng, c, t, z, alpha):
    """w > 0 with density proportional to (c + sqrt(t) w) exp(-z w - w^2/2), by the envelopes of Section 4.2."""
    st = math.sqrt(t)
    if z >= 0.0:
        coef = (c, st)
        gam = [2.0 * (j + 1) / (math.sqrt(z * z + 4.0 * (j + 1)) + z) for j in range(2)]
        lam = [z + g for g in gam]
        mass = [coef[j] * math.exp(0.5 * gam[j] ** 2) * math.factorial(j) / lam[j] ** (j + 1) for j in range(2)]
        while True:
            j = 0 if rng.random() * (mass[0] + mass[1]) < mass[0] else 1
            w = sum(rng.exponential() for _ in range(j + 1)) / lam[j]
            if rng.random() <= math.exp(-0.5 * (w - gam[j]) ** 2):
                return w
    g0 = 1.0 / math.sqrt(2.0 * math.pi)
    wts = (alpha * t * ndtr(-z), st * (g0 - G(z, 1.0)), st * g0)
    tot = sum(wts)
    while True:
        p = rng.random() * tot
        if p < wts[0]:
            while True:
                v = rng.standard_normal()
                if v > z:
                    break
        elif p < wts[0] + wts[1]:
            v = -math.sqrt(-2.0 * math.log1p(-rng.random() * (-math.expm1(-0.5 * z * z))))
        else:
            v = math.sqrt(2.0 * rng.exponential())
        if rng.random() <= (alpha * t + st * v) / (alpha * t + st * abs(v)):
            return v - z


def _no_zero(rng, U, x, s, alpha, rtol=1e-14, maxit=2200):
    """Y_s with drift alpha from x > 0 given no zero by time s, by the minimum (Proposition 4.4)."""
    m = _bisect(lambda q: passage_tail(x - q, s, alpha) < U, 0.0, x, lambda lo, hi: min(lo, x - hi), rtol, maxit)
    c = x - m
    return m + math.sqrt(s) * drift_position(rng, c, s, (c - alpha * s) / math.sqrt(s), alpha)


def forward_drift(rng, x, s, mu, alpha, rtol=1e-14, maxit=2200):
    """Algorithm 6: (Y_s, L_s) under P^alpha_x (Proposition 4.5)."""
    U = rng.random()
    if U > drift_tail(0.0, x, s, mu, alpha):
        return _no_zero(rng, U, x, s, alpha, rtol, maxit), 0.0
    r = _bisect(lambda q: drift_tail(q, x, s, mu, alpha) >= U, 0.0, s / mu,
                lambda lo, hi: min(lo, (s - mu * hi) / mu), rtol, maxit)
    c, t = x + r, s - mu * r
    st = math.sqrt(t)
    z = (c - alpha * t) / st
    ratio = math.exp(log_ndtr(-z) - math.log(G(z, 1.0))) if alpha != 0.0 else 0.0
    if rng.random() <= mu * c / (mu * c + 2.0 * t * (1.0 + alpha * st * ratio)):
        return 0.0, r
    return st * drift_position(rng, c, t, z, alpha), r


# Section 3: two-sided sticky Brownian motion
def forward_two_sided(rng, x, s, mu, rtol=1e-14, maxit=2200):
    """(Y^pm_s, L_s) from the signed position x (Proposition 3.1), with L_s by inversion as in Proposition 4.3 at
    alpha = 0."""
    U = rng.random()
    sgn = 1.0 if x > 0 else -1.0
    ax = abs(x)

    def tail(q):  # P{L_s >= q}
        c, t = ax + q, s - mu * q
        return ndtr(-c / math.sqrt(t)) + 0.5 * erfcx(c / math.sqrt(2.0 * t)) * math.exp(-c * c / (2.0 * t))
    if x != 0.0 and U > tail(0.0):
        return sgn * _no_zero(rng, U, ax, s, 0.0, rtol, maxit), 0.0
    r = _bisect(lambda q: tail(q) >= U, 0.0, s / mu, lambda lo, hi: min(lo, (s - mu * hi) / mu), rtol, maxit)
    c, t = ax + r, s - mu * r
    wts = (mu * c / t, 1.0, 1.0)  # the atom at 0, then each sign, by Proposition 3.1
    p = rng.random() * sum(wts)
    if p < wts[0]:
        return 0.0, r
    side = 1.0 if p < wts[0] + wts[1] else -1.0
    return side * (math.sqrt(c * c + 2.0 * t * rng.exponential()) - c), r


class SignedSkeleton(Skeleton):
    """The skeleton of |Y^pm| with a sign on each positive value (Corollary 3.1). Its query is Algorithm 5.

    alpha is the radial drift of Section 4.2; it acts only on queries after the last point.
    """

    def __init__(self, mu, alpha=0.0):
        super().__init__(mu)
        self.sg, self.alpha = [], alpha

    def add(self, s, z, a, th, sign=0.0):
        i = super().add(s, z, a, th)
        self.sg.insert(i, sign if z > 0.0 else 0.0)
        return i

    def signed(self, i):
        return self.sg[i] * self.z[i]

    @classmethod
    def start(cls, x, mu, alpha=0.0):
        """The skeleton {(0, x, 0)} from the signed position x."""
        R = cls(mu, alpha)
        R.add(0.0, abs(x), 0.0, 0.0, 1.0 if x > 0 else -1.0)
        return R

    @classmethod
    def bridge(cls, rng, x, y, r, T, mu):
        """The completed skeleton of the bridge from (0, x, 0) to (T, y, r), signed ends; for r = 0, x y > 0."""
        R = cls(mu)
        R.T = T
        R.add(0.0, abs(x), 0.0, 0.0, 1.0 if x > 0 else -1.0)
        R.add(T, abs(y), r, T - mu * r, 1.0 if y > 0 else -1.0)
        if r > 0.0:
            R.complete(rng, 0)
        return R

    def query(self, rng, u):
        """Algorithm 5: the query on the absolute values, then the sign of the new point. Returns (Y^pm_u, L_u)."""
        mu = self.mu
        i = bisect.bisect_left(self.s, u)
        if i < len(self.s) and self.s[i] == u:
            return self.signed(i), self.a[i]
        if i == len(self.s):
            if self.T is not None:
                raise ValueError('query time beyond the end of the bridge')
            m = i - 1
            if self.alpha != 0.0:
                z, a = forward_drift(rng, self.z[m], u - self.s[m], mu, self.alpha)
            else:
                z, a = forward(rng, self.z[m], u - self.s[m], mu)
            sign = self.sg[m] if a == 0.0 else (1.0 if rng.random() < 0.5 else -1.0)
            self.add(u, z, self.a[m] + a, self.th[m] + (u - self.s[m]) - mu * a, sign)
            if a > 0.0 and self.z[m] + z > 0.0:
                self.complete(rng, m)
            return sign * z, self.a[m] + a
        constant = self.a[i] == self.a[i - 1]
        nb = self.sg[i - 1] if self.z[i - 1] > 0.0 else self.sg[i]
        z, a = Skeleton.query(self, rng, u)
        j = self.s.index(u)
        if z > 0.0:
            self.sg[j] = nb if constant else (1.0 if rng.random() < 0.5 else -1.0)
        return self.signed(j), a
