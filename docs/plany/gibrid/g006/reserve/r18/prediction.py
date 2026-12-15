"""Pure R18 query; labels and current-session presence are prohibited."""
from fractions import Fraction as Q
import math
from constants import ESTIMATES,ENDS,quarter,NAMES
from features import build,prices
from linear import dot
from rational_sum import add
from numeric import compare_cost


def query(f,row):
    if {'Y','y','rv','jump','tp','real','today_session','real_session'}.intersection(row):
        raise ValueError('query contains realized/future fields')
    if row['ticker'] not in NAMES or type(row['h']) is not int:raise ValueError('panel/key type')
    if (row['branch'],row['ticker'],row['h'])!=(f.branch,f.ticker,22):raise ValueError('query identity')
    s=row['s'];year,q=quarter(s)
    expected=str(year) if str(year)==f.branch[1:] else f'{year}Q{q}'
    if not f.cut<=s<=ENDS[f.branch] or row['block']!=expected:raise ValueError('query vintage/date')
    B,XP,T=prices(row);ready=row['ready_T']
    if not isinstance(ready,bool):raise ValueError('explicit readiness required')
    if ready:
        if not f.cut<=row['d']<s:raise ValueError('uncompleted source date')
        if not all(isinstance(row[k],float) and math.isfinite(row[k]) and abs(row[k])<=1 for k in ('z','z_next')):
            raise ValueError('missing current measured feature')
        z,znext=Q(row['z']),Q(row['z_next'])
    else:
        if row.get('z') is not None or row.get('z_next') is not None:raise ValueError('inactive feature must be NA')
        z=znext=None
    x=build(row,f.C if f.ready else Q(1))
    zhat=eta=deltaL=None;active=bool(f.ready and ready and f.varz)
    if not f.ready:mu=dict.fromkeys(ESTIMATES,row['B'])
    else:
        dx=tuple(add(a,-b) for a,b in zip(x,f.centers[:3]))
        h0=add(f.qbar,dot(dx[:2],f.beta0))
        hr=add(f.qbar,dot(dx,f.betaR))
        if not ready:h=dict.fromkeys(ESTIMATES,h0)
        else:
            zhat=add(f.centers[3],dot(dx,f.gamma));eta=add(z,-zhat);deltaL=add(z,-znext)
            if not f.varz:h=dict.fromkeys(ESTIMATES,hr)
            else:
                shared=add(f.qbar,dot(dx,f.betaJ[:3]));b=f.betaJ[3];bar=f.centers[3]
                h=dict(R=hr,J=add(shared,(z-bar)*b),E=add(shared,(zhat-bar)*b),L=add(shared,(znext-bar)*b))
                if add(h['J'],-h['E'])!=b*eta or add(h['J'],-h['L'])!=b*deltaL:
                    raise ArithmeticError('source substitution identity')
        mu={k:float(B*max(Q(0),v)) for k,v in h.items()}
        if not all(math.isfinite(v) and v>=0 for v in mu.values()):raise ArithmeticError('mean export overflow')
    result={k:row[k] for k in ('branch','block','h','ticker','s','d')}
    result.update(B=row['B'],XP=row['XP'],T=row['T'],ready_T=ready,ready_meta=f.ready,active=active,
                  var_z_positive=bool(f.varz) if f.ready else None,var_b_positive=bool(f.varb) if f.ready else None,
                  beta_z_zero=f.betaJ[3]==0 if f.ready else None,identity_checked=active,
                  x0=float(x[0]) if f.ready else None,x1=float(x[1]),b=float(x[2]),
                  z=float(z) if z is not None else None,z_next=float(znext) if znext is not None else None,
                  zhat=float(zhat) if zhat is not None else None,eta=float(eta) if eta is not None else None,
                  eta_zero=eta==0 if eta is not None else None,eta_sign=(eta>0)-(eta<0) if eta is not None else None,
                  next_equal=deltaL==0 if deltaL is not None else None,
                  _zhat=zhat,_eta=eta)
    for key in ESTIMATES:
        m=mu[key];result['mu_'+key]=m
        choose=f.ready and compare_cost(m,row['XP'],row['B'])<0
        result['S_'+key]=row['XP'] if choose else row['B'];result['codeS_'+key]='XP' if choose else 'B'
        result['C_'+key]=min(max(m,min(row['B'],row['XP'])),max(row['B'],row['XP']))
    return result
