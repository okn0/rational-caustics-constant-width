"""Exact certificates for the triangle quotient, using only the standard library.

Each test specializes all but one Laurent coordinate modulo a prime. One
maximal minor retains both extremal degrees computed BEFORE specialization.
Further minors reduce the one-coordinate gcd to a Laurent unit. The tested
coordinates exhaust the cyclotomic power basis. No floating point roots.
"""
from functools import lru_cache
from itertools import combinations
from math import gcd
import random
import sys

P = 65537


def exact_divide(a, b):
    assert b[-1] == 1 and len(a) >= len(b)
    a = a.copy()
    c = [0] * (len(a) - len(b) + 1)
    for k in reversed(range(len(c))):
        c[k] = a[k+len(b)-1]
        for j, value in enumerate(b):
            a[k+j] -= c[k]*value
    assert not any(a)
    return c


@lru_cache(None)
def cyclotomic(n):
    v = [-1]+[0]*(n-1)+[1]
    for d in range(1, n):
        if n % d == 0:
            v = exact_divide(v, cyclotomic(d))
    return v


def plus(a, b, c=1):
    assert len(a) == len(b)
    return tuple(x+c*y for x, y in zip(a, b))


def times(a, c):
    return tuple(c*x for x in a)


def exponent_rows(q, m=None):
    # w has order q. If 3 divides q use omega = w^(q/3).
    # Otherwise use the independent basis 1,omega over Q(w).
    pol = cyclotomic(q)
    d = len(pol)-1
    pw = [(1,)+(0,)*(d-1)]
    for _ in range(q):
        v = pw[-1]
        pw.append(plus((0,)+v[:-1], pol[:-1], -v[-1]))
    assert pw[q] == pw[0]

    def v(j, i):
        if q % 3 == 0:
            return pw[(j+i*(q//3)) % q]
        p = pw[j % q]
        zero = (0,)*d
        return (p+zero, zero+p, times(p+p, -1))[i % 3]

    def terms(z, s):
        return [(z,1),(0,s)]

    def prod(a,b):
        return [(x+y,u*v0) for x,u in a for y,v0 in b]

    def scale(c,a):
        return [(x,c*y) for x,y in a]

    def square(a):
        return prod(a,a)

    # For m = 1 modulo q the ratio is -3*((w+1)/(w-1))^2.
    # Otherwise use -3*(V+1)*(m*(V+1)*(w-1)-(w+1)*(V-1))
    #                   / ((m-1)*(V-1)^2*(w-1)), V=w^m.
    if m is None:
        den = square(terms(1,-1))
        num = scale(-3,square(terms(1,1)))
    else:
        plus_v, minus_v = terms(m,1),terms(m,-1)
        den = scale(m-1,prod(square(minus_v),terms(1,-1)))
        num = scale(-3,prod(plus_v,scale(m,prod(plus_v,terms(1,-1)))+
                                       scale(-1,prod(minus_v,terms(1,1)))))

    def mult(j,i,a):
        return tuple(map(sum,zip(*(times(v(j+l,i),c) for l,c in a))))

    common = gcd(*mult(0,0,den),*mult(0,0,num))
    assert common >= 1

    def cell(j, i):
        raw_a = plus(mult(j,i+1,den),mult(j,i+2,den),-1)
        raw_y = mult(j,i,num)
        assert all(x % common == 0 for x in raw_a+raw_y)
        a = tuple(x//common for x in raw_a)
        y = tuple(x//common for x in raw_y)
        assert any(a) and any(y)
        pm = [[(plus(times(a, s), y, e), s) for s in (1, -1)] for e in (1, -1)]
        if q % 2:
            return pm
        return [pm[0]+[(x, -c) for x, c in pm[1]]]

    rows = []
    for j in range(q//gcd(q, 6)):
        cells = [cell(j, i) for i in range(3)]
        if q % 3:
            row = [entry for cols in cells for entry in cols]
        else:
            row = [sum(group, []) for group in zip(*cells)]
        rows.append(row)
    return rows


def axpy(out, p, c, shift):
    for e, a in p.items():
        j = e+shift
        b = (out.get(j, 0)+c*a) % P
        if b:
            out[j] = b
        else:
            out.pop(j, None)


def laurent_gcd(a, b):
    def normalize(p):
        if not p:
            return {}
        j = min(p)
        return {e-j: c for e, c in p.items()}

    a, b = normalize(a), normalize(b)
    while b:
        d = max(b)
        inv = pow(b[d], -1, P)
        while a and max(a) >= d:
            e = max(a)
            axpy(a, b, -a[e]*inv, e-d)
        a, b = b, normalize(a)
    return a


def coordinate_witness(rows, h, seed):
    r = len(rows[0])
    dim = len(rows[0][0][0][0])
    rng = random.Random(seed)
    values = [rng.randrange(2, P-1) for _ in range(dim)]
    values[h] = 1

    def specialize(cell):
        bounds = (min(x[h] for x, _ in cell), max(x[h] for x, _ in cell))
        poly = {}
        for x, sign in cell:
            c = sign
            for b, e in zip(values, x):
                c = c*pow(b, e, P) % P
            axpy(poly, {0: 1}, c, x[h])
        return poly, bounds

    data = [[specialize(cell) for cell in row] for row in rows]

    @lru_cache(None)
    def det(indices):
        if not indices:
            return {0: 1}, (0, 0)
        out, lo, hi = {}, 10**6, -10**6
        for k, row in enumerate(indices):
            p, (i, j) = data[row][len(indices)-1]
            d, (u, v) = det(indices[:k]+indices[k+1:])
            lo, hi = min(lo, i+u), max(hi, j+v)
            for e, c in p.items():
                axpy(out, d, c*(-1)**(k+len(indices)-1), e)
        return out, (lo, hi)

    common = {}
    preserved = None
    used = []
    for indices in combinations(range(len(rows)), r):
        p, (lo, hi) = det(indices)
        if not p:
            continue
        if min(p) == lo and max(p) == hi and not preserved:
            preserved = (indices, lo, hi)
        if len(common) != 1:
            common = laurent_gcd(common, p)
            used.append(indices)
        if preserved and len(common) == 1:
            return preserved, used
    return preserved, common


def check(q, m=None):
    rows = exponent_rows(q,m)
    d = len(rows[0][0][0][0])
    certificates = []
    for h in range(d):
        first, rest = coordinate_witness(rows, h, 170104 + q*1000 + h)
        if not first or not isinstance(rest, list):
            raise ArithmeticError((q, h, first, "gcd", len(rest)))
        certificates.append((first, rest))
    print("q", q, "m", m, "matrix", (len(rows), len(rows[0])),
          "coordinates", d, "max minors for gcd", max(len(x[1]) for x in certificates),
          "retained widths", sorted({x[0][2]-x[0][1] for x in certificates}), flush=True)


def exceptions():
    # phi(n) >= sqrt(n/2). The largest necessary phi is 28.
    failures = []
    for q in range(7, 2*28**2+1):
        dim = sum(gcd(i, q) == 1 for i in range(q))
        r = (3 if q % 3 else 1)*(1+q % 2)
        if dim//(1 if q % 3 else 2) < 2*(r+1):
            failures.append(q)
    return failures


if __name__ == "__main__":
    assert all(P % a for a in range(2, 257))
    exc = exceptions()
    assert exc == [7, 8, 9, 10, 11, 12, 13, 14, 15, 18]
    for test in (list(map(int, sys.argv[1:])) or [q for q in exc if q >= 10]):
        check(test)
    if not sys.argv[1:]:
        for q,m in [(7,31),(8,13),(9,7),(9,13),(12,19),(12,7)]:
            check(q,m)
