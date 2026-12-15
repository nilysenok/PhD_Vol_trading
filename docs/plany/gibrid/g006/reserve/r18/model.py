"""R18 exact shared training frame; no loaders or historical execution."""
from dataclasses import dataclass
from fractions import Fraction as Q
import hashlib,json,math
from constants import NAMES,ENDS,quarter
from features import build,prices
from linear import mean,centered,solve,independent,dot
from rational_sum import add


def history_rows(rows,cut,ticker,branch):
    if ticker not in NAMES:raise ValueError('outside panel')
    kept=[];seen=set()
    for r in rows:
        if r['branch']!=branch or r['ticker']!=ticker:continue
        if type(r['h']) is not int or r['h']!=22:raise ValueError('only h22')
        key=(branch,r['block'],ticker,r['s'])
        if key in seen:raise ValueError('duplicate archived request')
        seen.add(key)
        if r['s']>=cut or not r.get('tp') or r['tp']>=cut:continue
        if not r.get('real',False) or not r['ready_T']:continue
        if len(r['block'])==4 or quarter(r['s'])!=quarter(r['tp']):continue
        expected=f'{quarter(r["s"])[0]}Q{quarter(r["s"])[1]}'
        if r['block']!=expected:raise ValueError('source vintage mismatch')
        y,q=quarter(r['s']);start=f'{y}-{3*q-2:02d}-01'
        if not start<=r['d']<r['s']:raise ValueError('historical composition not completed')
        if r['s']<'2015-01-01' or r['tp']<=r['s']:raise ValueError('invalid training dates')
        if ticker=='IRAO' and r['tp']=='2015-01-20':continue
        if not isinstance(r['Y'],float) or not math.isfinite(r['Y']) or r['Y']<0:
            raise ValueError('invalid known target')
        if not isinstance(r['z'],float) or not math.isfinite(r['z']) or abs(r['z'])>1:
            raise ValueError('missing measured feature on ready row')
        prices(r);kept.append(r)
    return sorted(kept,key=lambda r:r['s'])


@dataclass
class Fit:
    branch:str
    ticker:str
    cut:str
    n:int
    dates:int
    ready:bool
    last_s:str=''
    last_tp:str=''
    n_zero:int=0
    C:object=None
    qbar:object=None
    centers:object=None
    beta0:object=None
    betaR:object=None
    betaJ:object=None
    gamma:object=None
    varb:object=None
    varz:object=None
    ranks:object=None
    keys_sha:str=''
    moments_sha:str=''


def key_digest(rows):
    stream=''.join(json.dumps([r['branch'],r['block'],22,r['ticker'],r['s'],r['tp']],
                             separators=(',',':'))+'\n' for r in rows)
    return hashlib.sha256(stream.encode()).hexdigest()


def fit(rows,cut,ticker,branch):
    end={'E2016':'2016-01-01','E2018':'2018-01-01'}
    year,q=quarter(cut)
    if branch not in end or not '2015-01-01'<=cut<=end[branch] or cut!=f'{year}-{3*q-2:02d}-01':
        raise ValueError('outside declared fit cut')
    past=history_rows(rows,cut,ticker,branch);n=len(past);dates=len({r['s'] for r in past})
    f=Fit(branch,ticker,cut,n,dates,dates>=22,keys_sha=key_digest(past))
    if past:f.last_s=max(r['s'] for r in past);f.last_tp=max(r['tp'] for r in past)
    f.n_zero=sum(r['Y']==0 for r in past)
    if not f.ready:return f
    f.C=mean(Q(r['B']) for r in past)
    full=[(*build(r,f.C),Q(r['z'])) for r in past]
    response=[Q(r['Y'])/Q(r['B']) for r in past]
    center,qbar,gram,rhs=centered(full,response)
    betas=[];ranks=[]
    for size in (2,3,4):
        g=[row[:size] for row in gram[:size]]
        penalized=[[add(g[i][j],22 if i==j else 0) for j in range(size)] for i in range(size)]
        betas.append(solve(penalized,rhs[:size]));ranks.append(len(independent(g)))
    g=[row[:3] for row in gram[:3]];target=[row[3] for row in gram[:3]]
    kept=independent(g);gamma=[Q(0)]*3
    if kept:
        values=solve([[g[i][j] for j in kept] for i in kept],[target[i] for i in kept])
        for j,value in zip(kept,values):gamma[j]=value
    if any(dot(row,gamma)!=v for row,v in zip(g,target)):raise ArithmeticError('OLS residual')
    f.qbar=qbar;f.centers=center;f.beta0,f.betaR,f.betaJ=betas
    f.gamma=tuple(gamma);f.varb=gram[2][2]/n;f.varz=gram[3][3]/n
    f.ranks=tuple(ranks)+(len(kept),)
    if not f.varb and (f.betaR[:2]!=f.beta0 or f.betaR[2]):raise ArithmeticError('constant b changed R')
    if not f.varz and (f.betaJ[:3]!=f.betaR or f.betaJ[3]):raise ArithmeticError('constant z changed J')
    objects=[f.C,qbar,*center,*[v for row in gram for v in row],*rhs]
    payload=json.dumps([[str(x.numerator),str(x.denominator)] for x in objects],separators=(',',':'))
    f.moments_sha=hashlib.sha256(payload.encode()).hexdigest()
    return f
