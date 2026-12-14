"""K536. Conditional RV by the participation event of the target session."""
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from . import krug531_533 as spell
from .krug531_533 import flow,day,KEY,K,ROOT

EXTRA = ('events.csv',)
FEATURES = ['B','speed','transport','state_id']


def event(m):
    # Rank against the previous observations only. Code 2 is censored.
    v = np.asarray(m,dtype=float)
    flag = np.full(len(v),2,dtype=int)
    if len(v)>22:
        w = np.lib.stride_tricks.sliding_window_view(v,23)
        ok = np.isfinite(w).all(1)
        flag[22:][ok] = w[ok,-1]>np.partition(w[ok,:22],-2,axis=1)[:,-2]
    prev = np.r_[2,flag[:-1]]
    mark = np.where(flag==2,4,np.where(flag==1,1+prev,0))
    return prev,mark


def movement(bars,dates):
    minute = bars.timestamp.dt.hour*60+bars.timestamp.dt.minute
    ix = minute.between(600,1100)
    v = (bars.close*bars.volume)[ix].to_numpy()
    row = pd.Index(dates).get_indexer(bars.timestamp[ix].dt.normalize())
    col = ((minute[ix]-600)//10).to_numpy()
    grid = np.full((len(dates),51),np.nan)
    grid[row[row>=0],col[row>=0]] = v[row>=0]
    prev = np.vstack((np.full((1,51),np.nan),grid[:-1]))
    ok = np.isfinite(grid)&np.isfinite(prev)
    va,vb = np.where(ok,grid,0.),np.where(ok,prev,0.)
    valid = (ok.sum(1)>=24)&(va.sum(1)>0)&(vb.sum(1)>0)
    diff = np.cumsum(flow.ratio(va)-flow.ratio(vb),axis=1)[:,:-1]
    return np.where(valid,np.abs(diff).mean(1),np.nan)


@lru_cache(None)
def prepare(end):
    x,z = spell.checked(end)
    x = x.copy()
    ref = pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv')
    ref = ref[ref.source_id=='S02'].set_index(['block','ticker'])
    manifest = pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
    prev = np.empty(len(x),dtype=int)
    label = prev.copy()
    for t,b in x.groupby('ticker'):
        bars = flow.read(t,end,ref)
        if day.audit.digest(bars)!=manifest.loc[(end,t),'sha256']:
            raise ValueError('input changed')
        m = movement(bars,b.date)
        np.testing.assert_array_equal(m[:-1],b.transport.to_numpy()[1:])
        prev[b.index],label[b.index] = event(m)
    x['state_id'] = prev*2+x.speed.gt(0).to_numpy()
    targets = x[KEY].rename(columns={'date':'tp'}).assign(mark=label)
    z = z.merge(x[KEY+['state_id']],on=KEY,validate='many_to_one')
    g = z.merge(targets,on=['ticker','tp'],how='left',validate='many_to_one')
    if g.mark.isna().any() or not g.tp.gt(g.date).all():
        raise ValueError('invalid target')
    return x,g,None


def partition(r,state,mark,prior):
    k = len(prior)
    counts = np.bincount(state*k+mark,minlength=k*6).reshape(6,k)
    sums = np.bincount(state*k+mark,weights=r,minlength=k*6).reshape(6,k)
    a = (r.sum()+22)/(len(r)+22)
    n = counts.sum(1)
    direct = (sums.sum(1)+22*a)/(n+22)
    q = (counts.sum(0)+prior)/(len(r)+3)
    p = (counts+22*q)/(n[:,None]+22)
    mu = (sums.sum(0)+22*a)/(counts.sum(0)+22)
    size = (sums+22*mu)/(counts+22)
    if len(r):
        means = np.divide(sums,counts,out=np.zeros_like(sums,dtype=float),where=counts>0)
        np.testing.assert_allclose((counts*means).sum(1),sums.sum(1),rtol=1.e-13)
    np.testing.assert_allclose(p.sum(1),1.,atol=1.e-14,rtol=0.)
    return direct,q,p,mu,size


def calibrate(r,state,mark):
    short = np.array([0,1,1,1,2])[mark]
    direct,q,p,mu,size = partition(r,state,short,np.ones(3))
    _,_,p5,_,size5 = partition(r,state,mark,np.array([1.,1/3,1/3,1/3,1.]))
    w = p5[:,1:4].sum(1)
    np.testing.assert_allclose(w,p[:,1],rtol=1.e-13)
    factors = np.stack([direct,(p*mu).sum(1),(p*size).sum(1),(p5*size5).sum(1)],axis=1)
    pred = np.column_stack((p[:,1]/(p[:,0]+p[:,1]),np.full(6,q[1]/(q[0]+q[1])),
                        np.full(6,mu[1]),size[:,1],(p5[:,1:4]*size5[:,1:4]).sum(1)/w))
    if not (np.isfinite(factors)&(factors>0)).all():
        raise ValueError('conditional mean')
    return factors,pred,dict(n=len(r),known=int((short!=2).sum()),events=int((short==1).sum()))


def fit(data,cut):
    model = day.fit(data,cut)
    z = data[1]
    result = {}
    for (h,t),g in z[(z.tp<cut)&~z.drop_train].groupby(['h','ticker']):
        p = spell.base_fit(g,model[h].loc[t,22])
        r = g.y.to_numpy()/spell.baseline(g,h,*p)[1]
        result[h,t] = p,calibrate(r,g.state_id.to_numpy(),g.mark.to_numpy())
    return model,result


def adjust(q,h,model):
    stat,params = model
    v = pd.DataFrame(index=q.index,columns=[0,'v0',*K,*[f'd{k}' for k in K],
                     'p','q','s5','s22','s63'],dtype=float)
    details = []
    for t,g in q.groupby('ticker'):
        if (h,t) in params:
            p,(f,pred,info) = params[h,t]
        else:
            p = (stat[h].loc[t,22],)
            empty = np.array([],int)
            f,pred,info = calibrate(np.array([]),empty,empty)
        c = spell.baseline(g,h,*p)[1]
        s = g.state_id.fillna(4).to_numpy(dtype=int)
        d = f[s,0]
        v.loc[g.index,['p','q','s5','s22','s63']] = pred[s]
        v.loc[g.index,0] = c
        v.loc[g.index,'v0'] = c
        for j,k in enumerate(K,1):
            v.loc[g.index,k] = c*f[s,j]
            v.loc[g.index,f'd{k}'] = c*d
            details.append(dict(h=h,ticker=t,k=k,**info,
                       changed=int((abs(np.log(f[s,j]/d))>1.e-12).sum())))
    return v,details


def events(branch):
    year = day.VAL[branch]
    data = prepare(f'{year}-12-31')
    cut = pd.Timestamp(year,1,1)
    model = fit(data,cut)
    z = data[1]
    for h,g in z[(z.date>=cut)&(z.tp.dt.year==year)&(z.y>0)].groupby('h'):
        v = adjust(g[KEY+FEATURES],h,model)[0]
        known = g.mark.ne(4)
        hit = g.mark.between(1,3)
        alarm = known&v.p.ge(.2)
        false = alarm&~hit
        r = g.y/v[0]
        def brier(p):
            return ((hit[known].astype(float)-p[known])**2).mean()
        ratio = v[22]/v.d22
        diff = (g.y/v.d22)*(1/ratio-1)+np.log(ratio)
        yield dict(branch=branch,h=h,n=len(g),known=known.sum(),events=hit.sum(),
            dates=g.tp[hit].nunique(),continued=g.mark.eq(2).sum(),brier=brier(v.p),brier0=brier(v.q),
            alerts=alarm.sum(),false=false.sum(),cost=diff[false].sum()/len(g),
            **{f'mae{k}':abs(r[hit]-v[f's{k}'][hit]).mean() for k in K})


if __name__=='__main__':
    check = '--check' in sys.argv
    spell.preflight()
    day.early(533,sys.modules[__name__],check)
    rows = [r for b in ('full','T2019') for r in events(b)]
    day.save(ROOT/'early_533/events.csv',pd.DataFrame(rows).to_csv(index=False),check)
