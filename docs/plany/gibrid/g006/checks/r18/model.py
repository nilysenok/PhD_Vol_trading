"""Independent R18+A exact models and all four documented fallback cases."""
from dataclasses import dataclass
from fractions import Fraction as Q
import hashlib,json
from numeric import binary,difference
from math18 import total,dot,means,centered,gram,rank,ridge,project,log64

MODELS=('R','J','E','L')

def feature(B,XP,T,C):
    B,XP,T=map(binary,(B,XP,T))
    if min(B,XP,T,C)<=0:raise ValueError('positive levels')
    return [log64(B/C),log64(XP/B),log64(T/XP)]

@dataclass
class Fit:
    ready:bool
    n:int
    dates:int
    last_s:str=''
    last_tp:str=''
    keys_sha:str=''
    n_zero:int=0
    C:object=None
    qbar:object=None
    avg:object=None
    beta0:object=None
    betaR:object=None
    betaJ:object=None
    gamma:object=None
    varb:object=None
    varz:object=None
    ranks:object=None
    moments_sha:object=None
    normal_errors:object=None

def fit(rows):
    if len({r['s']for r in rows})!=len(rows):raise ValueError('duplicate personal query')
    rows=sorted(rows,key=lambda r:r['s']);n=len(rows);nd=len(rows)
    h=hashlib.sha256()
    for r in rows:
        key=[r['branch'],r['source_block'],22,r['ticker'],r['s'],r['tp']]
        h.update((json.dumps(key,separators=(',',':'),ensure_ascii=True)+'\n').encode('ascii'))
    f=Fit(nd>=22,n,nd,max((r['s']for r in rows),default=''),max((r['tp']for r in rows),default=''),h.hexdigest(),sum(r['Y']==0 for r in rows))
    if not f.ready:return f
    C=total(binary(r['B'])for r in rows)/n
    v=[[*feature(r['B'],r['XP'],r['T'],C),binary(r['z'])]for r in rows]
    y=[binary(r['Y'])/binary(r['B'])for r in rows]
    av=means(v);qbar=total(y)/n;X=centered(v,av);G=gram(X)
    rhs=[total(r[j]*(t-qbar)for r,t in zip(X,y))for j in range(4)]
    b0,bR,bJ=(ridge(G,rhs,k)for k in (2,3,4));gamma,rk=project(G)
    if G[3][3]==0:assert bJ[:3]==bR and bJ[3]==0
    if G[2][2]==0:assert bR[:2]==b0 and bR[2]==0 and bJ[2]==0
    f.C=C;f.qbar=qbar;f.avg=tuple(av);f.beta0=b0;f.betaR=bR;f.betaJ=bJ;f.gamma=gamma
    f.varb=G[2][2]/n;f.varz=G[3][3]/n
    f.ranks=tuple([rank([r[:k]for r in G[:k]])for k in (2,3,4)]+[rk])
    data=[C,qbar,*av,*[a for row in G for a in row],*rhs]
    f.moments_sha=hashlib.sha256(json.dumps([[a.numerator,a.denominator]for a in data],separators=(',',':')).encode()).hexdigest()
    f.normal_errors=(Q(0),)*4
    return f

def issue(f,q):
    if {'Y','tp','real','has_session'}&set(q):raise ValueError('query contains future/membership')
    B,XP,T=map(binary,(q['B'],q['XP'],q['T']))
    if min(B,XP,T)<=0:raise ValueError('source levels')
    ready=bool(q['ready_T']);active=bool(f.ready and ready and f.varz>0)
    z=binary(q['z'])if ready else None;zn=binary(q['z_next'])if ready else None
    pred=eta=None;hh=None;checked=False;mu=[float(B)]*4
    if f.ready:
        x=feature(float(B),float(XP),float(T),f.C);dx=[x[i]-f.avg[i]for i in range(3)]
        h0=f.qbar+dot(dx[:2],f.beta0);hR=f.qbar+dot(dx,f.betaR)
        if ready:
            pred=f.avg[3]+dot(dx,f.gamma);eta=z-pred
            hJ=f.qbar+dot([*dx,z-f.avg[3]],f.betaJ)
            hE=f.qbar+dot([*dx,pred-f.avg[3]],f.betaJ)
            hL=f.qbar+dot([*dx,zn-f.avg[3]],f.betaJ)
            if active:
                assert hJ-hE==f.betaJ[3]*eta
                assert hJ-hL==f.betaJ[3]*(z-zn);checked=True
            hh=[hR,hJ,hE,hL]if f.varz>0 else[hR]*4
        else:hh=[h0]*4
        mu=[float(B*max(Q(0),a))for a in hh]
    S=[];C=[];codes=[]
    for m in mu:
        code='XP'if difference(binary(m),XP,B).sign()>0 else'B'
        S.append(float(XP if code=='XP'else B));codes.append(code)
        C.append(float(min(max(binary(m),min(B,XP)),max(B,XP))))
    return dict(mu=mu,S=S,C=C,codes=codes,ready_meta=f.ready,ready_T=ready,active=active,
                z=z,z_next=zn,zhat=pred,eta=eta,identity_checked=checked,h=hh,
                varz=f.varz,z_equals_next=(z==zn)if ready else None,
                eta_zero=(eta==0)if pred is not None else None,
                reason='not_ready_T'if not ready else'cold_n_lt22'if not f.ready else'')
