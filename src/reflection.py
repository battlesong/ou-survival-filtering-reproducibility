"""Independent reflection and small-step checks."""
from mpmath import mp
import sympy as sp
mp.dps=80
u=sp.symbols('u',positive=True)
f=1/sp.sqrt(u)+sp.sqrt(u)
assert sp.simplify(sp.diff(f,u)-(u-1)/(2*u**sp.Rational(3,2)))==0
assert sp.simplify(sp.diff(f,u,2)-(3-u)/(4*u**sp.Rational(5,2)))==0
print('Monotonicity derivative and second derivative checked.')
s,v,g,g0,gp,pg,pdg=sp.symbols('s v g g0 gp pg pdg')
rhs=(g/s-gp)*pg
kernel=((g-g0)/(s-v)-gp)*pdg
assert sp.simplify(rhs - (g/s-gp)*pg)==0
assert sp.simplify(-kernel-(gp-(g-g0)/(s-v))*pdg)==0
# Compare the new source to the exact Brownian reflection formula when g(s) is constant.
for a,d,T in [('0.35','0.25','0.5'),('2.0','0.1','0.35'),('0.5','2.0','3.0')]:
    a,d,T=map(mp.mpf,(a,d,T))
    phi=lambda x,t:mp.exp(-x*x/(2*t))/mp.sqrt(2*mp.pi*t)
    q=mp.quad(lambda t:(a/t)*phi(a,t)*phi(-d,T-t)/phi(a-d,T),[0,T/4,T/2,3*T/4,T])
    e=mp.exp(-2*a*d/T)
    print('Volterra, constant barrier, a,d,T:',a,d,T,'absolute error',mp.nstr(abs(q-e),8))
    assert abs(q-e)<mp.mpf('1e-50')
# Check small-time constants at representative clearances, keeping alpha*u*v=1/2.
for delta in map(mp.mpf,['1e-2','1e-4','1e-6','1e-8']):
    alpha=2/mp.sinh(delta)
    H=2*mp.sinh(delta/2)**2
    h=2*mp.sinh(delta/4)**2
    C=delta**mp.mpf('1.5')/(4*mp.sqrt(mp.e))
    u=v=1/mp.sqrt(2*alpha)
    two=-mp.expm1(-alpha*H*u)/(2*mp.sqrt(mp.e))
    lower=mp.expm1(alpha*H*u)/(2*mp.sqrt(mp.e))
    u=u/mp.sqrt(3)
    v=3*u
    three=-mp.expm1(-alpha*min(u*H,(u+v)*h+h*h))/(2*mp.sqrt(mp.e))
    print('Step',delta,'normalized coefficients for two upper / two lower / three upper',*[mp.nstr(x,16) for x in (two/C,lower/C,three*mp.sqrt(3)/C)])
    for x in (two/C,lower/C,three*mp.sqrt(3)/C): assert abs(x-1) < delta
sw=1-mp.mpf('1e-6')
print('Variance switch worst relative difference',mp.nstr(sw**-2-1,25))
