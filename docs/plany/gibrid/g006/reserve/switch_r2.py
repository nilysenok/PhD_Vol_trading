"""R2. Delayed feedback, separately for each h and each prefix."""
import numpy as np
import pandas as pd

RULES = ('a','b','c')


def loss(z):
    if not ((z>0)&np.isfinite(z)).all():
        raise ValueError('loss input')
    return z-1-np.log(z)


def ratio(p):
    if not (np.isfinite(p[['f','g']])&p[['f','g']].gt(0)).all(axis=None):
        raise ValueError('forecast')
    return np.log1p((p.f-p.g)/p.g)


def known(hist,tau):
    if not hist.date.lt(hist.tp).all():
        raise ValueError('time')
    t = hist.loc[hist.date.lt(tau)&hist.tp.lt(tau)].sort_values(['date','ticker']).copy()
    a = ratio(t)
    z = t.rv/t.f
    d = a-z*np.expm1(a)
    if not np.isfinite(d).all() or not (np.isfinite(z)&z.gt(0)).all():
        raise ValueError('training')
    return t.assign(s=np.sign(a),z=z,d=d,positive=(z>1).astype(float),
                    excess=(z-1).where(z>1),deficit=(1-z).where(z<=1))


def forecast(hist,request,tau):
    if request.date.lt(tau).any() or request.duplicated(['ticker','date']).any():
        raise ValueError('request')
    p = request[['ticker','date','f','g']].copy().reset_index(drop=True)
    t = known(hist,tau)
    c = ratio(p)
    s = np.sign(c)
    cols = ['z','positive','excess','deficit','d']
    local = pd.MultiIndex.from_arrays([s,p.ticker],names=['s','ticker'])
    def aggregate(by,index):
        group = t.groupby(by)[cols]
        return (a.reindex(index,fill_value=0.).to_numpy(float)
                for a in (group.sum(),group.count()))
    total,n = aggregate(['s'],s)
    own,k = aggregate(['s','ticker'],local)
    market = (total+17*np.asarray([1.,.5,0.,0.,0.]))/(n+17)
    personal = np.where(k>0,(own+17*market)/(k+17),market)
    za,prob,excess,deficit,dc = personal.T
    zb = 1+prob*excess-(1-prob)*deficit
    p = p.assign(za=za,prob=prob,zb=zb,da=c-za*np.expm1(c),
                 db=c-zb*np.expm1(c),dc=np.where(s==0,0.,dc))
    for k in RULES:
        u = (n[:,0]>0)&s.ne(0)&p['d'+k].gt(0)
        p['u'+k] = u.astype(int)
        p['w'+k] = p.g.where(u,p.f)
    if not (np.isfinite(p[['za','zb','da','db','dc','prob']]).all(axis=None)
            and p.za.gt(0).all() and p.zb.gt(0).all() and p.prob.between(0,1).all()):
        raise ValueError('estimated moments')
    return p


def estimate(p):
    rows = []
    for q in (2,3,4):
        tau = pd.Timestamp(2018,3*q-2,1)
        request = p.loc[p.date.dt.quarter.eq(q)].reset_index(drop=True)
        a = forecast(p,request,tau)
        pd.testing.assert_frame_equal(a,forecast(p.loc[p.tp<tau],request,tau),check_exact=True)
        b = p.copy()
        b.loc[b.tp>=tau,'rv'] = 1.
        pd.testing.assert_frame_equal(a,forecast(b,request,tau),check_exact=True)
        rows.append(a.assign(quarter=q,tp=request.tp,rv=request.rv))
    b = pd.concat(rows,ignore_index=True)
    if b.ticker.nunique()!=17 or not b.groupby('quarter').ticker.nunique().eq(17).all():
        raise ValueError('universe')
    z = b.rv/b.f
    d = ratio(b)-z*np.expm1(ratio(b))
    np.testing.assert_allclose(d,loss(z)-loss(b.rv/b.g),rtol=0.,atol=1.e-10)
    return b.assign(z=z,d=d,weight=1/(17*b.groupby('ticker').rv.transform('size')),
                    quarter_weight=1/(17*b.groupby(['quarter','ticker']).rv.transform('size')))


def metrics(b,h):
    summary,calibration = [],[]
    for period in ['all',2,3,4]:
        p = b if period=='all' else b[b.quarter==period]
        w = p.weight if period=='all' else p.quarter_weight
        np.testing.assert_allclose(w.sum(),1.,atol=1e-12,rtol=0.)
        def avg(x):
            if not np.isfinite(x).all():
                raise ValueError('nonfinite')
            return (x*w).sum()
        left,right = loss(p.z),loss(p.rv/p.g)
        reserve = avg(p.d.clip(lower=0))
        for k in RULES:
            u = p['u'+k]
            fp = u.eq(1)&p.d.lt(0)
            missed = u.eq(0)&p.d.gt(0)
            gain = avg(p.d*u)
            score = avg(loss(p.rv/p['w'+k]))
            used = gain/reserve if reserve>0 else np.nan
            if used>1+1e-10:
                raise ValueError('reserve')
            np.testing.assert_allclose([avg(left)-score,reserve-gain],
                [gain,avg(-p.d*fp)+avg(p.d*missed)],rtol=0.,atol=1e-10)
            summary.append(dict(h=h,period=period,rule='R2'+k.upper(),
                 n=len(p),K14=avg(left),K11=avg(right),score=score,
                 oracle=avg(np.minimum(left,right)),gain=gain,reserve=reserve,
                 used=used,switch=avg(u),false_mass=avg(fp),false_cost=avg(-p.d*fp),
                 missed_mass=avg(missed),missed_cost=avg(p.d*missed),
                 dmse=avg((p['d'+k]-p.d)**2),
                 zloss=avg(loss(p.z/p['z'+k])) if k!='c' else np.nan,
                 brier=avg((p.prob-(p.z>1).astype(float))**2) if k=='b' else np.nan))
        idx = np.searchsorted([.2,.4,.6,.8],p.prob,side='right')
        for j in range(5):
            take = idx==j
            mass = avg(take)
            calibration.append(dict(h=h,period=period,bin=j,n=int(take.sum()),mass=mass,
                 expected=avg(take*p.prob)/mass if mass else np.nan,
                 actual=avg(take*(p.z>1))/mass if mass else np.nan))
    return summary,calibration
