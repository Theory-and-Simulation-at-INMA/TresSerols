"""Prototype: g of a certified leaf by a 2D quadrature of a smooth
integrand, and Re G by its Hilbert transform in W.

On a leaf certified along axis a (E monotonic in y = x_a), with E as the
integration variable in place of y, dV = do di dE / |E_y|:

    g_leaf(W) = int_R(W) J do di,   J = 1 / |E_y| at the crossing,

over the region R(W) of the transverse square where W lies between the
face polynomials F_lo(o, i) = E(y_lo) and F_hi = E(y_hi). J is smooth on
the leaf; R(W) is bounded by level curves of the two bicubics, so the
inner lines take the plain Gauss rule between the face crossings and the
outer segments the t^2 substitution at the turning points (where a level
curve is tangent to the inner direction). As a function of W, g_leaf is
analytic between the strata: the faces' corner values, the critical values
of their edge cubics and their interior critical values. Re G follows from

    Re G(W) = PV int g(W') / (W - W') dW'
            = sum_j w_j (g_j - g(W)) / (W - W_j)
              + g(W) ln|(W - W_min) / (W - W_max)|

with fixed nodes W_j graded towards each stratum (g(W) = 0 outside the
leaf's range). Leaf boxes in the patch's coordinates; c[i, j, k] the
coefficient of x^i y^j z^k.
"""

import numpy as np

GX, GW = np.polynomial.legendre.leggauss(6)


def powers(v):
    return np.array([1.0, v, v * v, v * v * v])


def other_axes(a):
    return [(1, 2), (0, 2), (0, 1)][a]


class Leaf:
    """A certified leaf of the tricubic c: certified axis `axis`,
    transverse inner axis by `inner_local` (as the library chooses)."""

    def __init__(self, c, lo, hi, axis, inner_local):
        self.c = np.asarray(c, float).reshape(4, 4, 4)
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.a = axis
        oa, ob = other_axes(axis)
        self.inner, self.outer = (oa, ob) if inner_local == 0 else (ob, oa)
        # the line cubics along a: coefficient tensor L[k, p, q] of
        # y^k o^p i^q
        t = np.moveaxis(self.c, [self.a, self.outer, self.inner], [0, 1, 2])
        self.L = t
        ya, yb = self.lo[self.a], self.hi[self.a]
        self.faces = [np.einsum("kpq,k->pq", t, powers(y)) for y in (ya, yb)]
        self.o_lo, self.o_hi = self.lo[self.outer], self.hi[self.outer]
        self.i_lo, self.i_hi = self.lo[self.inner], self.hi[self.inner]
        self.y_lo, self.y_hi = ya, yb
        self._strata = None

    # --- polynomials -------------------------------------------------
    def line(self, o, i):
        """The cubic in y on the line at (o, i), coefficients A[k]."""
        return np.einsum("kpq,p,q->k", self.L, powers(o), powers(i))

    def face_at_outer(self, f, o):
        """Face f's cubic in i at outer o."""
        return powers(o) @ self.faces[f]

    def face_at_inner(self, f, i):
        """Face f's cubic in o at inner i."""
        return self.faces[f] @ powers(i)

    # --- g at one energy -----------------------------------------------
    def J(self, o, i, W):
        """1 / |E_y| at the line's crossing of W, 0 if none in the leaf."""
        A = self.line(o, i)
        r = real_roots(A[::-1] - np.array([0, 0, 0, W]), self.y_lo, self.y_hi)
        if not r:
            return 0.0
        y = r[0]
        return 1.0 / abs(A[1] + 2 * A[2] * y + 3 * A[3] * y * y)

    def inner_integral(self, o, W):
        bp = [self.i_lo, self.i_hi]
        for f in (0, 1):
            q = self.face_at_outer(f, o)
            bp += real_roots(
                q[::-1] - np.array([0, 0, 0, W]), self.i_lo, self.i_hi
            )
        bp = sorted(bp)
        s = 0.0
        for a, b in zip(bp[:-1], bp[1:]):
            if b - a <= 1e-14:
                continue
            m = 0.5 * (a + b)
            lo_v = powers(m) @ self.face_at_outer(0, o)
            hi_v = powers(m) @ self.face_at_outer(1, o)
            if (lo_v - W) * (hi_v - W) >= 0:
                continue
            x = a + (b - a) * 0.5 * (GX + 1)
            s += (
                (b - a)
                * 0.5
                * sum(w * self.J(o, xi, W) for xi, w in zip(x, GW))
            )
        return s

    def stationary(self, f, o):
        """Face f's stationary points along the inner axis at outer o,
        inside, as (i, value)."""
        q = self.face_at_outer(f, o)
        d = [3 * q[3], 2 * q[2], q[1]]
        out = []
        for r in real_roots(d, self.i_lo, self.i_hi, strict=True):
            out.append((r, powers(r) @ q))
        return out

    def turning_points(self, W, n=64):
        """Outer positions where a face's inner-stationary value is W."""
        out = []
        os_ = np.linspace(self.o_lo, self.o_hi, n + 1)
        for f in (0, 1):
            vals = [self.stationary(f, o) for o in os_]
            for j in range(n):
                va, vb = vals[j], vals[j + 1]
                if len(va) != len(vb):
                    continue
                for k in range(len(va)):
                    if (va[k][1] - W) * (vb[k][1] - W) < 0:
                        a, b = os_[j], os_[j + 1]
                        for _ in range(60):
                            m = 0.5 * (a + b)
                            sm = self.stationary(f, m)
                            if len(sm) != len(va):
                                break
                            if (va[k][1] - W) * (sm[k][1] - W) < 0:
                                b = m
                            else:
                                a = m
                        out.append(0.5 * (a + b))
        return out

    def g(self, W):
        bp = [(self.o_lo, 0), (self.o_hi, 0)]
        for f in (0, 1):
            for iv in (self.i_lo, self.i_hi):
                q = self.face_at_inner(f, iv)
                bp += [
                    (r, 0)
                    for r in real_roots(
                        q[::-1] - np.array([0, 0, 0, W]), self.o_lo, self.o_hi
                    )
                ]
        bp += [(t, 1) for t in self.turning_points(W)]
        bp.sort()
        s = 0.0
        for (a, ka), (b, kb) in zip(bp[:-1], bp[1:]):
            if b - a <= 1e-14:
                continue
            for x, w in segment_rule(a, b, ka, kb):
                s += w * self.inner_integral(x, W)
        return s

    # --- strata and the transform ---------------------------------------
    def strata(self):
        if self._strata is not None:
            return self._strata
        v = []
        for F in self.faces:
            P = lambda o, i: powers(o) @ F @ powers(i)  # noqa: E731
            for o in (self.o_lo, self.o_hi):
                for i in (self.i_lo, self.i_hi):
                    v.append(P(o, i))
            # edges: cubic in the free coordinate, its critical points
            for i in (self.i_lo, self.i_hi):
                q = F @ powers(i)
                for r in real_roots(
                    [3 * q[3], 2 * q[2], q[1]],
                    self.o_lo,
                    self.o_hi,
                    strict=True,
                ):
                    v.append(P(r, i))
            for o in (self.o_lo, self.o_hi):
                q = powers(o) @ F
                for r in real_roots(
                    [3 * q[3], 2 * q[2], q[1]],
                    self.i_lo,
                    self.i_hi,
                    strict=True,
                ):
                    v.append(P(o, r))
            v += [
                P(o, i)
                for o, i in interior_critical(
                    F, self.o_lo, self.o_hi, self.i_lo, self.i_hi
                )
            ]
        v = np.unique(np.round(v, 14))
        self._strata = v
        return v

    def w_nodes(self, levels=8, ratio=0.25, n=8):
        """Fixed nodes in W on the leaf's range, graded geometrically
        towards both ends of every stratum interval."""
        s = self.strata()
        X, Wt = [], []
        gx, gw = np.polynomial.legendre.leggauss(n)
        for a, b in zip(s[:-1], s[1:]):
            if b - a <= 1e-13 * (1 + abs(b)):
                continue
            m = 0.5 * (a + b)
            for end, far in ((a, m), (b, m)):
                h = far - end
                cuts = [0.0] + [ratio**k for k in range(levels, -1, -1)]
                for t0, t1 in zip(cuts[:-1], cuts[1:]):
                    p, q = end + h * t0, end + h * t1
                    X += list(p + (q - p) * 0.5 * (gx + 1))
                    Wt += list(abs(q - p) * 0.5 * gw)
        return np.array(X), np.array(Wt)

    def transform(self, Wq, **kw):
        """Re G and g of the leaf at the query energies."""
        X, Wt = self.w_nodes(**kw)
        G = np.array([self.g(x) for x in X])
        lo, hi = self.strata()[0], self.strata()[-1]
        reg, gq = [], []
        for W in Wq:
            gw = self.g(W) if lo < W < hi else 0.0
            r = np.sum(Wt * (G - gw) / (W - X))
            if gw:
                r += gw * np.log(abs((W - lo) / (W - hi)))
            reg.append(r)
            gq.append(gw)
        return np.array(reg), np.array(gq), (X, Wt, G)


def segment_rule(a, b, ka, kb):
    """Outer segment rule: t^2 towards an end of kind 1 (turning point),
    halves if both are; plain otherwise."""

    def graded(near, far):
        t = 0.5 * (GX + 1)
        return [
            (near + (far - near) * tt * tt, abs(far - near) * 0.5 * w * 2 * tt)
            for tt, w in zip(t, GW)
        ]

    if ka and kb:
        m = 0.5 * (a + b)
        return graded(a, m) + graded(b, m)
    if ka:
        return graded(a, b)
    if kb:
        return graded(b, a)
    return [
        (a + (b - a) * 0.5 * (x + 1), (b - a) * 0.5 * w)
        for x, w in zip(GX, GW)
    ]


def real_roots(coef, lo, hi, strict=False):
    """Real roots in [lo, hi] of the polynomial with coefficients `coef`
    (highest degree first)."""
    coef = np.trim_zeros(np.asarray(coef, float), "f")
    if len(coef) < 2:
        return []
    r = np.roots(coef)
    scale = max(1.0, abs(hi - lo))
    out = []
    for z in r:
        if abs(z.imag) < 1e-9 * scale:
            x = z.real
            if (lo < x < hi) if strict else (lo - 1e-12 <= x <= hi + 1e-12):
                out.append(min(max(x, lo), hi))
    return sorted(out)


def interior_critical(F, o_lo, o_hi, i_lo, i_hi, n=24):
    """Critical points of the bicubic F(o, i) inside the box: Newton from
    a grid, deduplicated."""

    def grad(o, i):
        po, pi = powers(o), powers(i)
        dpo = np.array([0, 1, 2 * o, 3 * o * o])
        dpi = np.array([0, 1, 2 * i, 3 * i * i])
        return np.array([dpo @ F @ pi, po @ F @ dpi])

    def hess(o, i):
        po, pi = powers(o), powers(i)
        dpo = np.array([0, 1, 2 * o, 3 * o * o])
        dpi = np.array([0, 1, 2 * i, 3 * i * i])
        d2o = np.array([0, 0, 2, 6 * o])
        d2i = np.array([0, 0, 2, 6 * i])
        return np.array(
            [[d2o @ F @ pi, dpo @ F @ dpi], [dpo @ F @ dpi, po @ F @ d2i]]
        )

    found = []
    for o in np.linspace(o_lo, o_hi, n):
        for i in np.linspace(i_lo, i_hi, n):
            p = np.array([o, i])
            for _ in range(40):
                H = hess(*p)
                if abs(np.linalg.det(H)) < 1e-300:
                    break
                step = np.linalg.solve(H, grad(*p))
                p = p - step
                if np.abs(step).max() < 1e-15:
                    break
            if (
                np.linalg.norm(grad(*p)) < 1e-10
                and o_lo < p[0] < o_hi
                and i_lo < p[1] < i_hi
                and not any(np.allclose(p, q, atol=1e-9) for q in found)
            ):
                found.append(p)
    return found
