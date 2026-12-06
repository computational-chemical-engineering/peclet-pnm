"""peclet.pnm._morse.hypot_cr: the correctly rounded hypot of the Morse leaf kernel (gate pinned at 10^4 rows, plus the guard family).

Run:  PYTHONPATH=<pnm build dir> python tests/python/test_morse_hypot.py
(registered as the `pnm_morse_hypot_cr` ctest under PECLET_PNM_BUILD_TESTS).

12000 deterministic rows: 2500 of the cylinder-leaf input distribution (in-plane components in
[-3, 3], near-equal pairs, ratios down to 1e-8), 2500 wide-range pairs (log2(b/a) in [-60, 0],
log2 a in [-1000, 1000]), 1000 exact ties (primitive Pythagorean triples with odd hypotenuse in
[2^53, 2^53.5), scaled by 2^k) and their 4000 one-ulp neighbours; 2000 midpoint-guard rows
(REVIEW-D1p F4: a = 2 j^2, b = 2 j, j in [2^26, 2^26.2), a^2 + b^2 = m^2 - 1 with m = a + 1 odd
> 2^53, a rounding midpoint, so the correctly rounded result is a; the ties do not reach the guard);
plus specials. Every normal result
must equal the correctly rounded (ties to even) value computed in exact integer arithmetic, on the
build's execution space and in the host loop, bitwise; specials as IEEE hypot. Also: hypot="libm"
is accepted on a host execution space and raises on a device one; an unknown policy raises.
"""

import math
import sys

import numpy as np

import peclet.pnm as pnm

M = pnm._morse
INF = math.inf


def cr_exact(x, y):
    """Correctly rounded (ties to even) hypot of two finite doubles by integer arithmetic; None for a
    subnormal result (E-M4 asks correct rounding of normal results only)."""
    x, y = abs(x), abs(y)
    if x == 0.0 and y == 0.0:
        return 0.0
    nx, dx = x.as_integer_ratio()
    ny, dy = y.as_integer_ratio()
    kx, ky = dx.bit_length() - 1, dy.bit_length() - 1
    K = max(kx, ky)
    N = (nx << (K - kx)) ** 2 + (ny << (K - ky)) ** 2          # x^2 + y^2 = N 2^(-2K)
    s = max(0, 58 - N.bit_length() // 2)
    W = N << (2 * s)
    r = math.isqrt(W)                                           # sqrt = (r + f) 2^(-K-s), f in [0, 1)
    rem = W - r * r                                             # f > 0 iff rem > 0
    drop = r.bit_length() - 53
    q, low, half = r >> drop, r & ((1 << drop) - 1), 1 << (drop - 1)
    if low > half or (low == half and (rem > 0 or (q & 1))):
        q += 1
    e = drop - K - s
    if q.bit_length() - 1 + e < -1022:
        return None
    try:
        return math.ldexp(float(q), e)
    except OverflowError:
        return INF


def ties(rng, n):
    """n exact ties: (a, b) of a primitive triple, c odd in [2^53, 2^53.5) (a midpoint of two
    doubles), a odd < 2^53, b even < 2^53.5; scaled by 2^k, k in [-1000, 960]; random signs/order."""
    out = []
    lo, hi = 1 << 53, int(2.0 ** 53.5)
    while len(out) < n:
        m = int(rng.integers(int(2 ** 26.0), int(2 ** 26.75)))
        k = int(rng.integers(1, m))
        if (m - k) % 2 == 0 or math.gcd(m, k) != 1:
            continue
        a, b, c = m * m - k * k, 2 * m * k, m * m + k * k
        if not (lo <= c < hi) or a >= (1 << 53):
            continue
        sh = int(rng.integers(-1000, 961))
        x, y = math.ldexp(float(a), sh), math.ldexp(float(b), sh)
        x, y = (x, y) if rng.random() < 0.5 else (y, x)
        out.append((x if rng.random() < 0.5 else -x, y if rng.random() < 0.5 else -y))
    return out


def guard(rng, n):
    """REVIEW-D1p F4: n rows (a, b) = (2 j^2, 2 j), j in [2^26, 2^26.2), random signs and order. a is an
    even double in [2^53, 2^54) (ulp 2), and hypot(a, b) = sqrt(m^2 - 1) lies just below m = a + 1, the
    midpoint of a and a + 2: correctly rounded it is a. Rounding fl(a^2 + b^2) loses the -1 and lands on
    the midpoint itself; the guard's exact sign test resolves it."""
    out = []
    for j in rng.integers(1 << 26, int(2.0 ** 26.2), n).tolist():
        a, b = 2 * j * j, 2 * j
        assert float(a) == a and (1 << 53) <= a < (1 << 54) and cr_exact(float(a), float(b)) == float(a)
        x, y = (float(a), float(b)) if rng.random() < 0.5 else (float(b), float(a))
        out.append((x if rng.random() < 0.5 else -x, y if rng.random() < 0.5 else -y))
    return out


def rows():
    rng = np.random.default_rng(20261127)
    n = 2500
    # the cylinder-leaf distribution (scripts/d1p/hypot_cr_probe.py of the study, scaled down)
    X = np.concatenate([rng.uniform(-3, 3, n // 2), rng.uniform(-3, 3, n // 4), rng.uniform(-3, 3, n - 3 * (n // 4))])
    Y = np.concatenate([rng.uniform(-3, 3, n // 2), X[n // 2:3 * (n // 4)] * (1 + rng.uniform(-1e-3, 1e-3, n // 4)),
                        rng.uniform(-3, 3, n - 3 * (n // 4)) * 10.0 ** rng.uniform(-8, 0, n - 3 * (n // 4))])
    la, lr = rng.uniform(-1000, 1000, n), rng.uniform(-60, 0, n)
    A = np.exp2(la)
    B = A * np.exp2(lr)
    sw = rng.random(n) < 0.5
    sg = np.where(rng.random((2, n)) < 0.5, -1.0, 1.0)
    WX, WY = np.where(sw, B, A) * sg[0], np.where(sw, A, B) * sg[1]
    T = ties(rng, 1000)
    tx, ty = [], []
    for x, y in T:
        tx += [x, math.nextafter(x, INF), math.nextafter(x, -INF), x, x]
        ty += [y, y, y, math.nextafter(y, INF), math.nextafter(y, -INF)]
    G = guard(np.random.default_rng(20261203), 2000)
    gx, gy = [g[0] for g in G], [g[1] for g in G]
    return np.concatenate([X, WX, tx, gx]), np.concatenate([Y, WY, ty, gy])


DMAX, DMIN, SUB = sys.float_info.max, sys.float_info.min, 5e-324
SPECIALS = [  # (x, y, expected IEEE hypot; nan = NaN)
    (0.0, 0.0, 0.0), (-0.0, -0.0, 0.0), (0.0, -3.0, 3.0), (3.0, 4.0, 5.0), (-5.0, 12.0, 13.0),
    (INF, math.nan, INF), (math.nan, -INF, INF), (math.nan, 1.0, math.nan), (2.0, math.nan, math.nan),
    (-INF, 3.0, INF), (DMAX, DMAX, INF), (DMAX, 1.0, DMAX), (DMIN, DMIN, cr_exact(DMIN, DMIN)),
    (SUB, 0.0, SUB), (1.0, 2.0 ** -60, 1.0), (1.0, 2.0 ** -61, 1.0),
    (1.0, math.nextafter(2.0 ** -60, 1.0), 1.0), (2.0 ** 500, 2.0 ** 499, cr_exact(2.0 ** 500, 2.0 ** 499)),
    (math.nextafter(2.0 ** 500, INF), 1e150, cr_exact(math.nextafter(2.0 ** 500, INF), 1e150)),
    (2.0 ** -400, 2.0 ** -401, cr_exact(2.0 ** -400, 2.0 ** -401)),
    (math.nextafter(2.0 ** -400, 0.0), 1e-121, cr_exact(math.nextafter(2.0 ** -400, 0.0), 1e-121)),
    (1e308, 1e308, cr_exact(1e308, 1e308)), (1.3e308, 1.3e308, INF), (1e-310, 1e-310, None),  # subnormal result: host == device only
]


def main():
    fails = []
    x, y = rows()
    sx = np.array([s[0] for s in SPECIALS])
    sy = np.array([s[1] for s in SPECIALS])
    dev, host = M.hypot_cr(np.concatenate([x, sx]), np.concatenate([y, sy]))
    dev, host = np.asarray(dev), np.asarray(host)
    nb = int(np.sum(dev.view(np.uint64) != host.view(np.uint64)))
    if nb:
        fails.append(f"device != host loop on {nb} rows")
    n = len(x)
    bad = sub = 0
    first = None
    for i in range(n):
        e = cr_exact(float(x[i]), float(y[i]))
        if e is None:
            sub += 1
            continue
        if float(dev[i]) != e or float(host[i]) != e:
            bad += 1
            if first is None:
                first = (float(x[i]).hex(), float(y[i]).hex(), float(dev[i]).hex(), float(e).hex())
    if bad:
        fails.append(f"{bad} misrounded rows, first x {first[0]} y {first[1]} got {first[2]} cr {first[3]}")
    for j, (a, b, want) in enumerate(SPECIALS):
        got = float(dev[n + j])
        if want is None:
            continue
        if (math.isnan(want) and not math.isnan(got)) or (not math.isnan(want) and got != want):
            fails.append(f"special hypot({a!r}, {b!r}) = {got!r}, expected {want!r}")
    # the libm policy: host execution spaces only; an unknown policy raises
    space = str(getattr(pnm, "execution_space", ""))
    # a 2x2x2 lattice of z-rotated-free cylinders (r 0.12, H/2 0.1) in the unit box
    cen = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) / 2 - 0.25
    tab = dict(typ=np.full(8, 2, np.int32), cen=cen, rot=np.repeat(np.eye(3)[None], 8, 0),
               par=np.tile([0.12, 0.1, 0.0], (8, 1)), part=np.arange(8, dtype=np.int32), share=np.zeros(8, np.int8),
               L=np.ones(3), corner=-0.5 * np.ones(3), h_min=1 / 32, h_max=1 / 32)
    pts = np.array([[0.11, 0.05, 0.07], [-0.2, 0.3, -0.31]])
    lk = np.zeros((2, 4), np.int64)
    dc, _ = M.leaf_eval(tab, pts, lk)
    try:
        dl, _ = M.leaf_eval(tab, pts, lk, hypot="libm")
        libm = "accepted"
        if np.max(np.abs(np.asarray(dl) - np.asarray(dc))) > 4 * 2.0 ** -52:
            fails.append("libm and cr leaf distances differ by more than 4 eps(1)")
    except RuntimeError:
        libm = "raises"
    host_space = space in ("OpenMP", "Serial", "Threads", "HPX")
    if (libm == "accepted") != host_space:
        fails.append(f"hypot='libm' {libm} on execution space {space!r}")
    try:
        M.leaf_eval(tab, pts, lk, hypot="fast")
        fails.append("hypot='fast' did not raise")
    except ValueError:
        pass
    print(f"pnm_morse_hypot_cr: {n} rows + {len(SPECIALS)} specials on {space}: misrounded {bad}, "
          f"subnormal results {sub} (host == device only), device != host {nb}; libm {libm}: "
          f"{'PASS' if not fails else 'FAIL'}")
    for f in fails:
        print("  " + f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
