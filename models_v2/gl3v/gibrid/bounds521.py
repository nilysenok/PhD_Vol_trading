"""K524. Worst-case shortfall, realized ratios and decaying positive mixtures."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from . import memory517 as memory
from .krug513_515 import raw,forecast,source,boundary,ROOT,save,KEY,HS,VAL,K,ENDS


def fit(data,cut):
    x,z = data
    pars = memory.parameters(z,cut,np.sort(x.ticker.unique()))
    train = z[(z.h>0)&(z.tp<cut)&~z.drop_train]
    tr = train.assign(sign=np.sign(train.offset))
    cols = ['h','sign','quarter']
    cell = tr.groupby(cols).r.agg(['sum','size'])
    c = ((cell['sum']+22)/(cell['size']+22)).rename('c')
    personal = tr.groupby(cols+['ticker']).r.agg(['sum','size']).join(c,on=cols)
    rate = (personal['sum']+22*personal.c)/(personal['size']+22)
    key = ['h','sign','ticker']
    rmax = rate.groupby(level=key).agg(['max','size'])
    tab = rmax['max'].where(rmax['size']>=2).rename('limit').to_frame()
    for name,b in tr.groupby(key):
        if len(b)>=22:
            v = np.sort(b.r.to_numpy())
            tab.loc[name,'lo'] = min(1.,v[(len(b)-1)//4])
            tab.loc[name,'hi'] = max(1.,v[(3*len(b)-1)//4])
    return pars,tab.reindex(columns=['limit','lo','hi'])


def project(v,b):
    d = v/b[:,None]-1.
    ok = (d[:,0]>=d[:,1])&(d[:,1]>=d[:,2])&(d[:,2]>0.)
    logs = np.log(d[ok])
    a = np.array([-17.,21.,-4.])
    violation = (logs*a).sum(axis=1)
    result = v.copy()
    ix = np.flatnonzero(ok)[violation>0]
    projected = logs[violation>0]-np.outer(violation[violation>0]/(a@a),a)
    result[ix] = b[ix,None]*(1.+np.exp(projected))
    return result,ok


def adjust(q,h,model):
    pars,tab = model
    v = np.column_stack([memory.adjust(q,i,pars)[22].to_numpy() for i in HS])
    b = q.B.to_numpy()
    v0 = v[:,HS.index(h)]
    limits = q.assign(h=h,sign=np.sign(q.offset)).join(tab,on=['h','sign','ticker'])
    high = limits.limit.to_numpy()
    lo = b*limits.lo.to_numpy()
    hi = b*limits.hi.to_numpy()
    formed,ok = project(v,b)
    avail = {5:np.isfinite(high),22:np.isfinite(lo),63:ok}
    out = pd.DataFrame({0:v0,
        5:np.where(avail[5]&(v0<b),np.minimum(b,np.maximum(v0,b*high)),v0),
        22:np.where(avail[22],np.clip(v0,lo,hi),v0),
        63:formed[:,HS.index(h)]},index=q.index)
    if not np.isfinite(out.loc[q.B.notna()].to_numpy()).all():
        raise ValueError('invalid band')
    details = []
    if 'y' in q:
        for t,ix in q.groupby('ticker').indices.items():
            for k in K:
                ratio = np.log(out[k].to_numpy()[ix]/v0[ix])
                y = q.y.to_numpy()[ix]
                coverage = int(((lo[ix]<=y)&(y<=hi[ix])).sum()) if k==22 else -1
                details.append(dict(h=h,ticker=t,k=k,available=int(avail[k][ix].sum()),
                    changed=int((abs(ratio)>1.e-12).sum()),up=int((ratio>1.e-12).sum()),
                    down=int((ratio< -1.e-12).sum()),covered=coverage))
    return out,details


def validation(branch):
    year = VAL[branch]
    data = memory.dataset(raw(f'{year}-12-31'))
    a = data[1].loc[data[1].h>0]
    blocks = list(pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]
    scores,details = [],[]
    for block in blocks:
        model = fit(data,block.start_time)
        q = a.loc[(a.date>=block.start_time)&(a.tp<=block.end_time)]
        for h,g in q.groupby('h'):
            z = g[g.y>0]
            v,rows = adjust(z,h,model)
            def loss(f):
                r = z.y/f
                if not (np.isfinite(r)&r.gt(0)).all():
                    raise ValueError('incomplete validation')
                return (r-np.log(r)-1).groupby(z.ticker).mean().mean()
            base,control = loss(z.B),loss(v[0])
            for k in K:
                val = loss(v[k])
                scores.append(dict(branch=branch,block=str(block),h=h,k=k,n=len(z),zeros=len(g)-len(z),
                     base=base,model=val,delta=val-base,names=z.ticker.nunique(),control=control))
            if block==blocks[-1]:
                details.extend(dict(branch=branch,**d) for d in rows)
    return scores,details


@lru_cache(None)
def panels(period):
    return memory.dataset(raw(ENDS[period]))


@lru_cache(maxsize=44)
def train(period,b):
    return fit(panels(period),boundary(period,b))


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = panels(period)[0]
    q = p[KEY].merge(x[KEY+['B','offset']],on=KEY,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(q[KEY],p[KEY])
    v = pd.DataFrame(index=q.index,columns=list(K),dtype=float)
    for b,g in q.groupby(q.date.dt.to_period('Q')):
        v.loc[g.index] = adjust(g,h,train(period,b))[0][list(K)]
    return forecast(p,v,n)


if __name__=='__main__':
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_bounds521.py'],check=True)
    path = ROOT/'early_521'
    path.mkdir(exist_ok=True)
    for name,pair in zip(['validation','diagnostics'],zip(validation('full'),validation('T2019'))):
        save(path/f'{name}.csv',pd.DataFrame(pair[0]+pair[1]).to_csv(index=False),'--check' in sys.argv)
