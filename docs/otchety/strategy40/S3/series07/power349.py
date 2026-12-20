"""Attainability on published counts only, without any price or external observations."""
from math import ceil,exp,sqrt,log,comb
from statistics import NormalDist
from scipy.stats import beta,binom

M=5247
N=10_000


def expected_max(m):
    gamma=.5772156649015329
    z=NormalDist().inv_cdf
    return (1-gamma)*z(1-1/m)+gamma*z(1-1/(m*exp(1)))


def z(m):
    q=NormalDist().inv_cdf
    return q(1-.05/m)+q(.8)


def compare():
    for m in (1,3824,3830,M,M+120,M+120+40*27+18,M+120+40*27+18+4*22):
        print('M',m,'z',round(z(m),6),'Holm',.05/m,'draws',20*m-1,
              'DSR multiple',round(expected_max(m),6) if m>1 else None)
    for count in (0,4,1031,3947):
        print('K',count,'U95',round(beta.ppf(.95,count+1,N-count),8))
    print('q=.0004',binom.cdf(4,N,.0004),sqrt(.0004*(1-.0004)/N))
    print('80%',beta.ppf(.2,5,N-4))
    print('10% relative',ceil((1-.0004)/(.0004*.1**2)-1.e-7))
    print('P <=4 when q=0.1, log10',(N*log(.9)+log(sum(comb(N,i)/9**i for i in range(5))))/log(10))
    for a,b in [(323,725),(324,729),(246,729),(120,155),(96,71),(48,34),(47,36),
                (60,44),(20,14),(12,12),(16,12),(48,36),(16,36)]:
        print(a,b,'pairs',*(round(z(M)/sqrt(v),4) for v in (a,b)))
    for a,b in ((161,162),(362,363),(45,75),(77,78),(18,75),(15,78),(23,24),(18,18)):
        print(a,b,'two samples',round(z(M)*sqrt(1/a+1/b),4))
    for delta in (.1,.2,.3,.5,1.):
        print(delta,'pairs needed',ceil((z(M)/delta)**2))
    print('median trial costs')
    for f in (12,24,48,96):
        print(f,49.2/f,3*1765/(7*f))
    for name,q,e in [('H',344,.63735),('314C',368,.63112),('346C',336,.62476)]:
        print(name,49.2*7/q,16.4/e)
    for t1,t2,u,v in [(6.25341180555,2.98020107762,16,12),
                      (70.9097055647,54.3118078063,16,12)]:
        print('gaps H',t1/3,t2/3,'per seat',t1/u,t2/v)


if __name__=='__main__':
    compare()
