"""R17 personal fit/query separation. Import has no IO or historical loader."""
from dataclasses import dataclass
from fractions import Fraction as Q
from datetime import date
import math
from features import build,prices,round_log
from linear import mean,ridge,project,dot
from rational_sum import add
from numeric import compare_cost

RULES=('S0','S1','SE','C0','C1','CE')
MEANS=('0','1','E')
NAMES=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')


def quarter(s):
    d=date.fromisoformat(s)
    return d.year,(d.month-1)//3+1


def history_rows(rows,cut,ticker,branch):
    kept=[];seen=set()
    for r in rows:
        if r['branch']!=branch or r['ticker']!=ticker:continue
        if r['h']!=22:raise ValueError('only h22')
        key=(r['branch'],r['block'],r['ticker'],r['s'])
        if key in seen:raise ValueError('duplicate archived training query')
        seen.add(key)
        if r['s']>=cut or not r.get('tp') or r['tp']>=cut:continue
        if not r.get('real',False) or not r['ready_T']:continue
        if quarter(r['s'])!=quarter(r['tp']):continue
        if len(r['block'])==4:continue # External annual vintage never becomes quarter training.
        expected=f'{quarter(r["s"])[0]}Q{quarter(r["s"])[1]}'
        if r['block']!=expected:raise ValueError('wrong source quarter vintage')
        if r['s']<'2015-01-01' or r['tp']<=r['s']:raise ValueError('invalid training dates')
        if r['ticker']=='IRAO' and r['tp']=='2015-01-20':continue
        y=r['Y']
        if not isinstance(y,float) or not math.isfinite(y) or y<0:raise ValueError('invalid matured Y')
        prices(r)
        kept.append(r)
    return sorted(kept,key=lambda r:r['s'])


@dataclass
class Fit:
    branch:str
    ticker:str
    cut:str
    n:int
    dates:int
    ready:bool
    C:Q=Q(1)
    xbar:tuple=(Q(0),Q(0))
    bbar:Q=Q(0)
    qbar:Q=Q(0)
    beta0:tuple=(Q(0),Q(0))
    beta1:tuple=(Q(0),Q(0),Q(0))
    gamma:tuple=(Q(0),Q(0))
    var_b:Q=Q(0)
    ranks:tuple=(0,0,0)
    last_s:str=''
    last_tp:str=''


def fit(rows,cut,ticker,branch):
    d=date.fromisoformat(cut)
    end={'E2016':'2016-01-01','E2018':'2018-01-01'}
    if branch not in end or not('2015-01-01'<=cut<=end[branch]) or d.day!=1 or d.month not in (1,4,7,10):
        raise ValueError('outside declared R17 fit cuts')
    past=history_rows(rows,cut,ticker,branch)
    dates=len({r['s'] for r in past})
    out=Fit(branch,ticker,cut,len(past),dates,dates>=22)
    if past:out.last_s=max(r['s'] for r in past);out.last_tp=max(r['tp'] for r in past)
    if not out.ready:return out
    out.C=mean(Q(r['B']) for r in past)
    v=[build(r,out.C) for r in past]
    y=[Q(r['Y'])/Q(r['B']) for r in past]
    x=[r[:2] for r in v];b=[r[2] for r in v]
    c0,q0,b0,g0,_,k0=ridge(x,y)
    c1,q1,b1,g1,_,k1=ridge(v,y)
    cg,bbar,gamma,kg=project(x,b)
    if c0!=c1[:2] or c0!=cg or q0!=q1:raise ArithmeticError('fit samples/centers differ')
    out.xbar=c0;out.bbar=bbar;out.qbar=q0
    out.beta0=b0;out.beta1=b1;out.gamma=gamma
    out.var_b=g1[2][2]/len(past)
    out.ranks=(len(k0),len(k1),len(kg))
    if not out.var_b and (b1[:2]!=b0 or b1[2]):raise ArithmeticError('constant b changed ridge')
    return out


def query(fitted,row):
    forbidden={'Y','y','rv','tp','real','real_session','today_session'}
    if forbidden.intersection(row):raise ValueError('query contains future/realized-label fields')
    if row['ticker']!=fitted.ticker or row['branch']!=fitted.branch or row['h']!=22:
        raise ValueError('fit/query identity mismatch')
    if row['s']<fitted.cut:raise ValueError('query before cut')
    end={'E2016':'2016-12-31','E2018':'2018-12-31'}
    if row['branch'] not in end or row['s']>end[row['branch']]:raise ValueError('query beyond early prefix')
    y,q=quarter(row['s'])
    block=str(y) if str(y)==row['branch'][1:] else f'{y}Q{q}'
    if row['block']!=block:raise ValueError('wrong source block')
    B,XP,T=prices(row)
    if not fitted.ready:
        mu=dict.fromkeys(MEANS,row['B'])
        x=(Q(0),Q(round_log(XP/B)),Q(round_log(T/XP)))
        bhat=None;eta=None
        z=dict.fromkeys(MEANS,Q(1));active=False
    else:
        x=build(row,fitted.C)
        dx=tuple(add(a,-b) for a,b in zip(x[:2],fitted.xbar))
        bhat=add(fitted.bbar,dot(dx,fitted.gamma))
        eta=add(x[2],-bhat)
        z0=add(fitted.qbar,dot(dx,fitted.beta0))
        active=bool(row['ready_T'] and fitted.var_b)
        if active:
            common=add(fitted.qbar,dot(dx,fitted.beta1[:2]))
            z1=add(common,(x[2]-fitted.bbar)*fitted.beta1[2])
            zE=add(common,(bhat-fitted.bbar)*fitted.beta1[2])
            if add(z1,-zE)!=fitted.beta1[2]*eta:raise ArithmeticError('control identity')
        else:z1=zE=z0
        z={'0':z0,'1':z1,'E':zE}
        mu={k:float(B*max(Q(0),v)) for k,v in z.items()}
        if not all(math.isfinite(v) and v>=0 for v in mu.values()):raise ArithmeticError('mu export overflow')
    result={k:row[k] for k in ('branch','block','h','ticker','s')}
    result.update(B=row['B'],XP=row['XP'],T=row['T'],ready_T=bool(row['ready_T']),
                  ready_meta=fitted.ready,var_b_positive=bool(fitted.var_b),
                  x0=float(x[0]) if fitted.ready else None,x1=float(x[1]),b=float(x[2]),
                  bhat=float(bhat) if bhat is not None else None,
                  eta=float(eta) if eta is not None else None,
                  eta_zero=eta==0 if eta is not None else None,
                  eta_sign=(eta>0)-(eta<0) if eta is not None else None,
                  beta_b_zero=fitted.beta1[2]==0,active=active,identity_checked=active)
    # Exact small eta/bhat are kept only in the live object for feature diagnostics.
    result['_bhat']=bhat;result['_eta']=eta
    for k in MEANS:
        result['mu'+k]=mu[k]
        choose_xp=fitted.ready and compare_cost(mu[k],row['XP'],row['B'])<0
        result['S'+k]=row['XP'] if choose_xp else row['B']
        result['codeS'+k]='XP' if choose_xp else 'B'
        result['C'+k]=min(max(mu[k],min(row['B'],row['XP'])),max(row['B'],row['XP']))
    return result
