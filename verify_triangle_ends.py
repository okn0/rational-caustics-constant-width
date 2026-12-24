"""Rigorous rational interval tests for the four critical-size grids.

Angles are given in turns. All interval arithmetic rounds outwards to
multiples of 10^-48. Floating point conversions are display only.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import gcd, lcm, factorial, comb
from collections import Counter

BASE = 10**48
PARAMETERS = [(7,1,31),(7,2,31),(7,3,31),(8,1,13),(8,3,13),
              (9,1,7),(9,2,13),(9,4,7),(12,1,19),(12,5,7)]


def box(a, b=None):
    if isinstance(a, I) and b is None:
        return a
    if b is None:
        b = a
    return I((a*BASE)//1, -((-b*BASE)//1))


class I:
    __slots__ = ("lo", "hi")

    def __init__(self, a, b):
        self.lo, self.hi = int(a), int(b)
        assert self.lo <= self.hi

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __add__(self, x):
        x = box(x)
        return I(self.lo+x.lo, self.hi+x.hi)

    __radd__ = __add__

    def __sub__(self, x):
        return self + (-x)

    def __rsub__(self, x):
        return (-self)+x

    def __mul__(self, x):
        x = box(x)
        products = (self.lo*x.lo, self.lo*x.hi, self.hi*x.lo, self.hi*x.hi)
        return I(min(products)//BASE, -((-max(products))//BASE))

    __rmul__ = __mul__

    def inverse(self):
        assert self.nz(), self
        return I(BASE**2//self.hi, -((-BASE**2)//self.lo))

    def __truediv__(self, x):
        return self*box(x).inverse()

    def __rtruediv__(self, x):
        return self.inverse()*x

    def __pow__(self, m):
        assert isinstance(m, int) and m >= 0
        return self*self**(m-1) if m else box(1)

    def nz(self):
        return self.lo > 0 or self.hi < 0

    def __repr__(self):
        return str((self.lo/BASE, self.hi/BASE))


def atan_inv(n, count=45):
    a = sum(F((-1)**j, (2*j+1)*n**(2*j+1)) for j in range(count))
    b = a+F((-1)**count, (2*count+1)*n**(2*count+1))
    return box(min(a, b), max(a, b))


PI = 16*atan_inv(5)-4*atan_inv(239)


@lru_cache(None)
def cos_turn(x):
    x = (x+F(1, 2)) % 1-F(1, 2)
    t = 2*x*PI
    assert t.lo > -4*BASE and t.hi < 4*BASE
    c = box(1)
    for j in reversed(range(40)):
        c = 1-t*t*c/((2*j+2)*(2*j+1))
    error = F(4**82, factorial(82))
    return c+box(-error, error)


def sin_turn(x):
    return cos_turn(F(1, 4)-x)


def cot(x):
    return cos_turn(x)/sin_turn(x)


class Grid:
    def __init__(self, q, p, m, conj=1, leading=True):
        self.q, self.p, self.m = q, p, m
        self.M = M = lcm(q, 6)
        self.J, self.N = M//2, M//6
        assert gcd(m, M) == gcd(p, q) == gcd(conj, M) == 1
        assert m % 6 == 1
        self.h = (F(conj, 6), F(conj*p, 2*q))
        # In the conjugate take an odd representative, as M is even.
        self.A = tuple(cot(y) for y in self.h)
        self.C = tuple(cot(m*y) for y in self.h)
        self.a = tuple(c*(c-a/m) for a,c in zip(self.A, self.C))
        self.mu = self.a[1]/self.a[0]
        self.labels = [(i, s) for i in range(3 if q % 3 else 1)
                       for s in ((1,-1) if q % 2 else (0,))]
        self.r = len(self.labels)
        self.conj = conj
        if leading:
            self.kernel = self.verify_low()

    def H(self, n, b):
        c = cot(n*self.m*self.h[b])
        return c*(n*c-self.A[b]/self.m)/self.a[b]

    def cubic(self, n):
        def single(A, C):
            m = self.m
            U = m*C-A
            Z = (1-C*C)/(2*C)
            V = n*Z-A
            return (A*U**2*V/2+(n*n*C*C+2*A*n*C-1)*U**2/2+
                    (m*m*C*Z+A*m*(C+Z)-1)*U*V)
        return single(self.A[1], self.C[1])-single(self.A[0], self.C[0])

    def verify_low(self):
        q, m, J = self.q, self.m, self.J
        assert self.N == self.r+1
        assert all(a.lo > 0 for a in self.a)
        assert (self.mu-1).nz() and (self.mu-3).nz()
        d = self.A[1]/(m*self.C[1])
        assert (d-F(1, m)).nz() and d.lo > -BASE and d.hi < BASE

        def ratio(y):
            return F(1+(y-1)*m, (y+1)*m-1)

        if q % 2:
            # C(-m(L+2)) has constant sign for L>=0.
            a,b,c = (self.cubic(-m*(2+i)) for i in range(3))
            top = (c-2*b+a)/2
            lin = b-a-top
            assert a.nz() and (top*a).lo > 0 and (lin*a).lo > 0
            r = -self.cubic(m*(J-2))/self.cubic(-m*(J+2))
            h = {J-4: 1/ratio(J-3), J-2: 1, J+2:r, J+4:r*ratio(J+3)}
        else:
            h = {J-1:1, J+1:ratio(J)}
        assert all(n%3 and n%q and box(v).nz() for n,v in h.items())
        gain = sum(v*(self.H(n, 1)-self.H(n, 0))*
                   (-1 if q%2 and n>J else 1) for n,v in h.items())
        assert gain.nz(), (q,self.p,gain)
        assert pow(m, -1, self.M) in h, "Translation outside the free block"
        if q in (7,8):
            assert all((d-F(i, m)).nz() for i in range(-m,m+1))
        # Top coefficients at Fourier exponents 1,3,5 and 2,4,6.
        for k in (1,2,3,4,5,6):
            # Real or imaginary part of (sqrt(3)+i*mu)^k
            # even j for cosine, odd j for sine, omitting a common sqrt(3).
            value = sum(comb(k,j)*(-1)**(j//2)*3**((k-j)//2)*self.mu**j
                        for j in range(1-k%2,k+1,2))
            assert value.nz(), (q,self.p,k,value)
        return h

    def terms(self, j, label):
        index, sign = self.labels[label]
        delta = self.M//3
        for i in range(3):
            if self.q % 3 and i != index:
                continue
            b = j*(self.M//self.q)+i*delta
            for h in (1,-1):
                for s in ((sign,) if sign else (1,-1)):
                    yield ((0, (b+delta)%self.M, h),
                           (0, (b-delta)%self.M, -h),
                           (1, b%self.M, s))

    def best(self, offset):
        # Return top three expressions, with a rigorous upper bound on
        # every value discarded. Assignments are not merged on ties.
        weights = [[(self.mu if b else box(1))*cos_turn(offset+F(k, self.M))
                    for k in range(self.M)] for b in range(2)]

        @lru_cache(None)
        def cell(j, column):
            return [(sum(s*weights[b][k] for b,k,s in expr), expr)
                    for expr in self.terms(j, column)]

        @lru_cache(None)
        def top(ids):
            if not ids:
                return [(box(0), ())], None
            candidates = []
            upper = None
            for i, j in enumerate(ids):
                scores, ceiling = top(ids[:i]+ids[i+1:])
                for a, terms in cell(j, len(ids)-1):
                    candidates.extend((x+a, expr+terms) for x,expr in scores)
                    if ceiling is not None:
                        z = ceiling+a.hi
                        upper = z if upper is None else max(z, upper)
            candidates.sort(key=lambda pair: -pair[0].lo)
            for x, _ in candidates[3:]:
                upper = x.hi if upper is None else max(upper, x.hi)
            return candidates[:3], upper
        return {ids: top(ids) for ids in combinations(range(self.N), self.r)}

    def check_tie(self, candidate):
        scores, ceiling = candidate
        a,b,c = [entry[0] for entry in scores]
        assert min(a.lo,b.lo) > max(c.hi, ceiling if ceiling is not None else c.hi)
        expr = scores[0][1]+tuple((i,k,-s) for i,k,s in scores[1][1])
        # At zero use cos(t)=cos(-t)=-cos(1/2-t).
        coeff = Counter()
        for i,k,s in expr:
            k = min(k, self.M-k)
            if k*4 > self.M:
                k,s = self.M//2-k,-s
            if k*4 != self.M:
                coeff[i,k] += s
        assert not any(coeff.values()), (self.q, self.p, coeff)
        return expr

    def direction(self, expr):
        return sum(s*(self.mu if b else box(1))*sin_turn(F(k*self.conj,self.M))
                   for b,k,s in expr)

    def variation(self, expr):
        return sum(s*(self.mu if b else box(1))*n*h*self.H(n,b)*
                   sin_turn(F(n*k,self.M)) for b,k,s in expr
                   for n,h in self.kernel.items())

    def verify_axis(self):
        t = self.best(F(0))
        rels = [(ids, self.check_tie(cand)) for ids,cand in t.items()]
        for (a,u),(b,v) in combinations(rels,2):
            x,y = self.direction(u),self.direction(v)
            if not (x.nz() and y.nz()):
                continue
            if not (self.variation(u)*y-self.variation(v)*x).nz():
                continue
            for k in range(2,self.M):
                if gcd(k,self.M)>1:
                    continue
                g = Grid(self.q,self.p,self.m,k,False)
                if (g.direction(u)*y-g.direction(v)*x).nz():
                    return a,b,k
        raise ValueError((self.q,self.p,"no separating pair"))


def strict(terms):
    scores, ceiling = terms
    if scores[0][0].lo > max(scores[1][0].hi, scores[2][0].hi,
                             ceiling if ceiling is not None else scores[2][0].hi):
        return scores[0][1]
    return None


def verify_wedge(g, tied):
    # A single linear form in cos(x),sin(x) giving a positive gap at
    # both endpoints gives a positive gap throughout this short arc.
    start = g.best(F(0))
    stop = g.best(F(1, 2*g.M))
    for ids in start:
        winner = strict(stop[ids])
        if not winner:
            continue
        if tied:
            g.check_tie(start[ids])
            if winner in [x[1] for x in start[ids][0][:2]]:
                return ids
        elif strict(start[ids]) == winner:
            return ids
    raise ValueError("no wedge proof")


if __name__ == "__main__":
    for param in PARAMETERS:
        g = Grid(*param)
        a,b,k = g.verify_axis()
        assert a == tuple(range(g.r)) and k == 5
        assert b in (tuple(range(1,g.r+1)), tuple(range(g.r-1))+(g.r,))
        assert verify_wedge(g, True) == a
        print(param, "separated, omitted", g.r, (set(range(g.N))-set(b)).pop(), "conjugate", k)
    for q in (10,11):
        for p in range(1,q//2+1):
            if gcd(q,p) == 1:
                g = Grid(q,p,1+lcm(6,q),1,False)
                print(q,p,"strict on closed wedge",verify_wedge(g,False))
