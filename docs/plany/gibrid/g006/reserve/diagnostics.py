"""Descriptive bounds only. No fitted rules or individual optimal paths persisted."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from geometry import covariance,correlation


def loss(z):
    if not ((z>0)&np.isfinite(z)).all():
        raise ValueError('loss input')
    return z-1-np.log(z)


def measurements(p,f,ref):
    y = p.rv.to_numpy()
    a,b = f.min(axis=1),f.max(axis=1)
    if not ((a<=ref)&(ref<=b)).all():
        raise ValueError('missing reference')
    raw = loss(y[:,None]/f)
    base = loss(y/ref)
    hull = loss(y/np.clip(y,a,b))
    discrete = raw.min(axis=1)
    if (hull>discrete+1e-12).any() or (discrete>base+1e-12).any():
        raise ValueError('ordering')
    axes = {'F':f,'E':y[:,None]-f,'X':np.log(f/ref[:,None]),'D':raw-base[:,None]}
    return axes,raw,np.column_stack([base,hull,discrete,y<a,y>b])


def groups(p,ref,w,measure):
    early = p.date.dt.month.to_numpy()<=6
    half = np.where(early,'H1','H2')
    state = p.state.to_numpy(dtype=int)
    if not np.isin(state,range(8)).all():
        raise ValueError('states')
    cross = np.array([f'{t}_{s}' for t,s in zip(half,state)])
    y = p.rv.to_numpy()
    side = np.select([y>ref,y<ref],['up','down'],'same')
    big = y/ref>=4.
    count = pd.Series(big).groupby(p.tp).transform('sum').to_numpy()
    shock = np.select([~big,count==1,count<=5],['rest','single','few'],'many')
    sets = [
        ('half',half,['H1','H2']),
        ('state',state,range(8)),
        ('cross',cross,[f'{h}_{i}' for h in ('H1','H2') for i in range(8)]),
        ('side',side,['up','down','same']),
        ('shock',shock,['single','few','many','rest'])]
    rec = []
    for axis,arr,keys in sets:
        sums = np.zeros(3)
        for k in keys:
            keep = arr==k
            n = keep.sum()
            dates = p.date[keep].nunique()
            mass = w[keep].sum()
            totals = (measure[keep]*w[keep,None]).sum(axis=0)
            sums += totals[:3]
            if n:
                totals[3:] /= mass
            else:
                totals[:] = np.nan
            rec.append((axis,k,n,dates,mass,*totals))
        np.testing.assert_allclose(sums,(w[:,None]*measure[:,:3]).sum(axis=0),atol=1e-12,rtol=0.)
    return rec,early,state


def families(p,clans,w,raw,f,d,b,early,state):
    keys = list(dict.fromkeys(clans))
    y = p.rv.to_numpy()
    delta,mins,ratio = [],[],[]
    for family in keys:
        idx = clans==family
        ratio.append((y[:,None]/f[:,idx]).mean(axis=1))
        delta.append(d[:,idx].mean(axis=1))
        mins.append(np.minimum(b,raw[:,idx].min(axis=1)))
    delta,mins,ratio = map(np.column_stack,(delta,mins,ratio))
    rec = []
    for s in range(8):
        rows = []
        for name,keep in [('H1',early),('H2',~early)]:
            k = keep&(state==s)
            dates = p.date[k].nunique()
            if k.any():
                avg = lambda v:(v[k]*w[k,None]).sum(axis=0)/w[k].sum()
                means = avg(ratio),avg(delta)
            else:
                means = (np.full(len(keys),np.nan),)*2
            rows.append((name,k.sum(),dates,*means))
        for i,key in enumerate(keys):
            mark = int(all(row[3][i]>1 for row in rows)) if min(r[2] for r in rows)>=22 else np.nan
            for name,n,dates,z,g in rows:
                rec.append((key,name,s,n,dates,z[i],g[i],mark))
    c,active = covariance(delta,w)
    r = np.full_like(c,np.nan)
    r[np.ix_(active,active)] = correlation(c,active)
    scores = (mins*w[:,None]).sum(axis=0)
    pairs = []
    for i in range(len(keys)-1):
        pooled = np.minimum(mins[:,i,None],mins[:,i+1:])
        gain = np.minimum(scores[i],scores[i+1:])-(pooled*w[:,None]).sum(axis=0)
        if (gain < -1e-12).any():
            raise ValueError('gain')
        pairs.extend((keys[i],keys[j],r[i,j],gain[j-i-1]) for j in range(i+1,len(keys)))
    return rec,pairs


def registration(out):
    x = next(q for q in out['rank'] if q[:4]==('all','all','X','R'))
    g1 = x[7]/x[4] if x[4] else np.nan
    g2 = max((val for _,_,corr,val in out['pairs'] if corr>=.95),default=np.nan)
    by = {q[1]:(q[5]-q[7])/q[4] for q in out['groups'] if q[0]=='cross' and q[3]>=22}
    rows = [[by[f'H1_{i}'],by[f'H2_{i}']] for i in range(8)
            if f'H1_{i}' in by and f'H2_{i}' in by]
    g3 = np.nan
    if len(rows)>=3:
        ranks = rankdata(np.asarray(rows),axis=0,method='average')
        if (np.ptp(ranks,axis=0)>0).all():
            g3 = np.corrcoef(ranks.T)[0,1]
    return [(f'R1_G{i}','T2019',22,tag,val,why if not np.isfinite(val) else '')
            for i,(tag,val,why) in enumerate([('dimension',g1,'no varying columns'),
                ('gain',g2,'no eligible pair'),('rho',g3,'insufficient states or tied ranks')],1)]
