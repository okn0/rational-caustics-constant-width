"""Additional finite comparisons independent of the strip inverse construction.

Rows are built by physical-frequency convolution. No column at +/-1 or any
odd linear resonance is used. Also check the raw contracted Fourier minor
in a truncated dual polynomial ring, without any harmonic selection rules.
These finite tests do not prove regularity or convergence of the iteration.
"""
from math import factorial, gcd, lcm, isqrt
from itertools import count
from functools import lru_cache

SMALL = [(7,1,31),(7,2,31),(7,3,31),(8,1,13),(8,3,13),
         (9,1,7),(9,2,13),(9,4,7),(12,1,19),(12,5,7)]


def factors(n):
    return [a for a in range(2,n+1) if n%a == 0 and all(a%k for k in range(2,isqrt(a)+1))]


@lru_cache(None)
def field(M):
    order = lcm(M,4)
    for k in count(2000000//order+1):
        prime = k*order+1
        if any(prime%j == 0 for j in range(2,isqrt(prime)+1)):
            continue
        div = factors(order)
        for a in range(2,1000):
            v = pow(a,k,prime)
            if all(pow(v,order//d,prime) != 1 for d in div):
                return prime, pow(v,order//M,prime), pow(v,order//4,prime)


class Modes:
    def __init__(self,q,p,m):
        self.M = lcm(6,q)
        self.q,self.p,self.m = q,p,m
        self.P,self.w,self.i = field(self.M)
        self.angles = (self.M//3,self.M*p//q)
        self.A = [self.cot(b,1) for b in range(2)]
        self.C = [self.cot(b,m) for b in range(2)]
        self.a = [c*(c-a*self.inv(m))%self.P for a,c in zip(self.A,self.C)]
        self.mu = self.a[1]*self.inv(self.a[0])%self.P

    def inv(self,n):
        return pow(n,-1,self.P)

    @lru_cache(None)
    def cot(self,b,n):
        z = pow(self.w,self.angles[b]*n,self.P)
        return self.i*(z+1)*self.inv(z-1)%self.P

    def cubic(self,n):
        # Two equal inputs at m and one physical input at n.
        m = self.m
        c = []
        for b in range(2):
            A,C = self.A[b],self.C[b]
            Z = self.cot(b,-2*m)
            U,V = m*C-A,n*Z-A
            c.append((A*U*U*V+(n*n*C*C+2*A*n*C-1)*U*U+
                      2*(m*m*C*Z+A*m*(C+Z)-1)*U*V)%self.P)
        return (c[1]-c[0])%self.P

    def middle(self):
        m = self.m
        J = self.M//2
        def ratio(x):
            return (1+(x-1)*m)*self.inv((x+1)*m-1)%self.P

        if self.q%2:
            b = -self.cubic(m*(J-2))*self.inv(self.cubic(-m*(J+2)))%self.P
            return {J-4:self.inv(ratio(J-3)),J-2:1,J+2:b,J+4:b*ratio(J+3)%self.P}
        return {J-1:1,J+1:ratio(J)}

    def H(self,n,b):
        c = self.cot(b,n*self.m)
        return c*(n*c-self.A[b]*self.inv(self.m))*self.inv(self.a[b])%self.P

    def rank(self):
        P,m,M,q = self.P,self.m,self.M,self.q
        cutoff = max(3*M,6*m+M)
        # Full labels, both real signs represented on complex Fourier basis.
        def available(n):
            return n%2 and n%3 and n%q and abs(n)!=1

        def row(L,seed,labels):
            out = {}
            for l,h in seed.items():
                n = L-l
                if not available(n):
                    continue
                out[n] = sum(sign*h*(l*self.cot(b,l)-self.A[b])*
                              (n*self.cot(b,n)-self.A[b])*self.inv(self.a[b])
                              for b,sign in labels)%P
            return {n:c for n,c in out.items() if c}

        first = {m:1,-m:1}
        secondary = None
        if q not in (7,8,9,12):
            r = (1+5*m)*self.inv(7*m-1)%P
            secondary = {5*m:1,-5*m:1,7*m:r,-7*m:r}
        data = []
        for L in range(-cutoff,cutoff+1):
            if not L:
                continue
            if L%2:
                if L%q==0 and L%3==0:
                    a = {L-2*m:self.cubic(L-2*m),L+2*m:self.cubic(-L-2*m)}
                    data.append((L,"E",{j:t for j,t in a.items() if available(j) and t}))
                continue
            if L%3==0 or L%q==0:
                data.append((L,"B",row(L,first,[(0 if L%3==0 else 1,1)])))
            if L%M==0:
                data.append((L,"D",row(L,secondary or first,[(0,-1),(1,1)])))
        pivots = {}
        for L,label,v in data:
            while v:
                n = min(v)
                a = v[n]
                if n not in pivots:
                    pivots[n] = {k:x*self.inv(a)%P for k,x in v.items()}
                    break
                for k,x in pivots[n].items():
                    v[k] = (v.get(k,0)-a*x)%P
                    if not v[k]:
                        del v[k]
            else:
                raise AssertionError((q,self.p,m,P,L,label))
        assert len(pivots)==len(data)
        return len(pivots)

    def wedge(self):
        P,N = self.P,self.M//6
        # polynomials in t^2 with coefficients in F_P[b]/b^2, as two lists
        shift = self.q%2
        power = {7:5,8:3,9:2,12:2}[self.q]+shift
        width = power+1
        def const(a):
            return [[a]+[0]*power,[0]*width]

        def add(x,y,sgn=1):
            return [[(u+sgn*v)%P for u,v in zip(a,b)] for a,b in zip(x,y)]

        def mul(x,y):
            r=const(0)
            for q in (0,1):
                for d in range(q+1):
                    for a,u in enumerate(x[d]):
                        if u:
                            for b,v in enumerate(y[q-d][:width-a]):
                                r[q][a+b]=(r[q][a+b]+u*v)%P
            return r

        def series(y,sign):
            # sin(t*(a+b*z))/t or cos(t*(a+b*z))
            a,b = y
            r=const(0)
            for l in range(width):
                k=2*l+sign
                u=(-1)**l*self.inv(factorial(k))
                r[0][l]=u*pow(a,k,P)%P
                if k:
                    r[1][l]=u*k*pow(a,k-1,P)*b%P
            return r

        h=self.middle()

        def trig(z,n):
            c,s=pow(z,n,P),pow(z,-n,P)
            return ((c+s)*self.inv(2)%P,(c-s)*self.inv(2*self.i)%P)

        def g(z,b):
            scale = 1 if not b else self.mu
            return (scale*trig(z,1)[1]%P,
                    -scale*sum(a*self.H(n,b)*trig(z,n)[0] for n,a in h.items())%P)

        def minor(z):
            points = []
            for j in range(N):
                vs=[z*pow(self.w,j*(self.M//self.q)+i*(self.M//3),P)%P for i in range(3)]
                tri=[g(v,0) for v in vs]
                cells=[]
                for i,v in enumerate(vs):
                    args=tuple((a-b)%P for a,b in zip(tri[(i+1)%3],tri[(i-1)%3]))
                    null=series(args,1)
                    cells.append([mul(null,series(g(v,1),e)) for e in range(1-shift,2)])
                if self.q%3:
                    row=sum(cells,[])
                else:
                    row=[add(add(a,b),c) for a,b,c in zip(*cells)]
                points.append(row+[const(1)])

            @lru_cache(None)
            def det(rows):
                if not rows:
                    return const(1)
                ans=const(0)
                for i,a in enumerate(rows):
                    ans=add(ans,mul(points[a][len(rows)-1],det(rows[:i]+rows[i+1:])),
                            (-1)**(len(rows)-1+i))
                return ans

            return det(tuple(range(N)))

        ref=None
        for z in (2,3,5,7,11):
            a,b=minor(z)
            assert all(x==0 for x in a[:power]+b[:shift]) and a[power] and b[shift]
            cosJ,sinJ=trig(z,self.M//2)
            u,v=(cosJ,sinJ) if shift else (sinJ,cosJ)
            pair=(a[power]*self.inv(u)%P,b[shift]*self.inv(v)%P)
            if ref is not None:
                assert pair==ref
            ref=pair
        return 2*(power-shift)


if __name__=="__main__":
    n=0
    for param in SMALL:
        case=Modes(*param)
        r=case.rank()
        k=case.wedge()
        n+=r
        print(*param,"rank",r,"power",k,flush=True)
    j=0
    for q in range(10,51):
        if q==12:
            continue
        for p in range(1,q//2+1):
            if gcd(q,p)==1:
                n+=Modes(q,p,1+lcm(6,q)).rank()
                j+=1
    print("physical-grid cases",len(SMALL)+j,"independent rows",n)
