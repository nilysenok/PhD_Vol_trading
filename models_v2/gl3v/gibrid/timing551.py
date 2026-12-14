"""K554. Separate intervention frequency from intervention timing."""
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from . import krug549_551 as mem
from .krug549_551 import K, ROOT, day, KEY, spell

EXTRA = ('timing.csv',)
FLOW = ['late_turn','late_energy','concentration']
FEATURES = mem.FEATURES+FLOW
B = np.log(1.2)*np.array([0.,1.,-1.])


def paired(v,e):
    if v.shape!=e.shape or v.shape[1]!=51:
        raise ValueError('intraday clock')
    valid = np.isfinite(v)&np.isfinite(e)&(v>=0)&(e>=0)
    pairs = valid[:,:25]&valid[:,26:]
    def parts(a):
        return np.where(pairs,a[:,:25],0.),np.where(pairs,a[:,26:],0.)
    a,b = parts(v)
    c,d = parts(e)
    t = a.sum(1)+b.sum(1)
    r = c.sum(1)+d.sum(1)
    ok = (pairs.sum(1)>=12)&(t>0)&(r>0)
    out = np.full((len(v),3),np.nan)
    out[ok,0] = b[ok].sum(1)/t[ok]
    out[ok,1] = d[ok].sum(1)/r[ok]
    out[ok,2] = ((a[ok]**2).sum(1)+(b[ok]**2).sum(1))/t[ok]**2
    return out


def session(bars,dates):
    time = bars.timestamp
    minute = time.dt.hour*60+time.dt.minute
    keep = minute.between(600,1100)&bars.open.gt(0)&bars.close.gt(0)&bars.volume.ge(0)
    x = bars[keep]
    minute = minute[keep]
    if (minute%10).any() or x.timestamp.duplicated().any() or x.timestamp.dt.second.ne(0).any():
        raise ValueError('clock')
    row = pd.Index(dates).get_indexer(x.timestamp.dt.normalize())
    col = ((minute-600)//10).to_numpy()
    def grid(values):
        a = np.full((len(dates),51),np.nan)
        ok = row>=0
        a[row[ok],col[ok]] = values.to_numpy()[ok]
        return a
    v = grid(x.close*x.volume)
    e = grid(np.log(x.close/x.open)**2)
    return np.vstack((np.full((1,3),np.nan),paired(v,e)[:-1]))


@lru_cache(None)
def prepare(end):
    x,z,_ = mem.prepare(end)
    x = x.copy()
    ref = pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv')
    ref = ref[ref.source_id=='S02'].set_index(['block','ticker'])
    sha = pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
    x[FLOW] = np.nan
    for t,g in x.groupby('ticker'):
        bars = spell.flow.read(t,end,ref)
        if day.audit.digest(bars)!=sha.loc[(end,t),'sha256']:
            raise ValueError('S02 changed')
        x.loc[g.index,FLOW] = session(bars,g.date)
    return x,z.merge(x[KEY+FLOW],on=KEY,how='left',validate='many_to_one'),None


def eligible(g):
    return mem.profile(g)[0]&np.isfinite(g[FLOW].to_numpy()).all(1)


def design(g,c):
    x = g[['B','week','incoming']].to_numpy()*c
    level = x[:,0]
    spread = np.log(x.max(1)/x.min(1))
    w = np.column_stack((spread,np.log(level),g[FLOW].to_numpy()))
    return level,w


def gates(w,median):
    high = w[:,0]>median+mem.TOL
    opposing = (w[:,2]-.5)*(w[:,3]-.5)<-mem.TOL
    return high,opposing,high&opposing


def correction(r):
    n = len(r)
    if not n:
        return None
    s = r.sum()
    return s/(22+n),(s-r.max())/(21+n),(s-r.min())/(21+n)


def estimate(g,cut):
    na,_,c,_,_,_ = mem.stages(g,cut)
    rows = g.loc[eligible(g)&g.date.ge(cut-pd.Timedelta(days=126))]
    n = len(rows)
    if min(n,na)<22:
        return na,n,None
    level,w = design(rows,c)
    y = rows.y.to_numpy()/level
    fit = mem.ridge(w,y[:,None])
    center = (y.sum()+22)/(n+22)
    residual = y-center-mem.predict(w,fit)[:,0]
    med = np.median(w[:,0])
    alpha = [correction(residual[ok]) for ok in gates(w,med)]
    return na,n,(c,fit,center,med,np.median(level),alpha)


def fit(data,cut):
    stat,result = day.fit(data,cut),{}
    for (h,t),g in mem.mature(data,cut).groupby(['h','ticker']):
        p,width,_ = mem.order.controls(g,h,stat[h].loc[t,22])
        result[h,t] = p,width,estimate(g,cut)
    return stat,result


def losses(r):
    return r[:,None]*np.expm1(-B)+B


def decision(r):
    return mem.choose(losses(np.maximum(0.,r)))


def respond(r,gate,alpha,robust):
    act = np.zeros(len(r),int)
    veto = 0
    if alpha is not None:
        a,lo,hi = alpha
        act[gate] = decision(r[gate]+a)
        if robust:
            reject = gate&(act!=0)&((act!=decision(r+lo))|(act!=decision(r+hi)))
            veto = int(reject.sum())
            act[reject] = 0
    return act,veto


def adjust(q,h,model,trace=False):
    stat,result = model
    out,rows = mem.frame(q),[]
    history = []
    for t,g in q.groupby('ticker'):
        d,(na,ns,param) = mem.fallback(g,h,t,stat,result,(0,0,None))
        out.loc[g.index] = np.repeat(d[:,None],len(out.columns),axis=1)
        ix = g.index[eligible(g)] if param is not None else g.index[:0]
        if len(ix):
            c,fit,center,med,level_med,alpha = param
            level,w = design(g.loc[ix],c)
            r = center+mem.predict(w,fit)[:,0]
            common = level*np.exp(B[decision(r)])
            out.loc[ix,'v0'] = level
            active = gates(w,med)
        for j,k in enumerate(K):
            veto = count = 0
            act = np.empty(0,dtype=int)
            if len(ix):
                gate = active[j]
                count = int(gate.sum())
                act,veto = respond(r,gate,alpha[j],k==63)
                out.loc[ix,k] = level*np.exp(B[act])
                out.loc[ix,f'd{k}'] = common
                if trace:
                    history.append(pd.DataFrame(dict(t=t,k=k,action=act,
                        quarter=g.loc[ix,'date'].dt.quarter.to_numpy(),
                        regime=(np.log(level/level_med)>mem.TOL)),index=ix))
            rows.append(dict(h=h,ticker=t,k=k,n_a=na,n_s=ns,available=len(ix),eligible=count,
                raised=int((act==1).sum()),lowered=int((act==2).sum()),veto=veto))
    if trace:
        return out,history
    return out,rows


def placebo(r,act):
    loss = losses(r)
    own = np.take_along_axis(loss,act[:,None],axis=1)[:,0]
    weights = np.bincount(act,minlength=3)/len(act)
    return own,(loss*weights).sum(1)


def timing(branch):
    year = day.VAL[branch]
    data = prepare(f'{year}-12-31')
    cut = pd.Timestamp(year,1,1)
    model = fit(data,cut)
    z = data[1]
    for h,g in z[(z.date>=cut)&(z.tp.dt.year==year)&(z.y>0)].groupby('h'):
        out,history = adjust(g.drop(columns='y'),h,model,True)
        r = g.y/out.v0
        for k in K:
            diff = pd.DataFrame(0.,index=g.index,columns=['own','placebo'])
            mixed = 0
            for b in history:
                if b.k.iloc[0]!=k:
                    continue
                for _,p in b.groupby(['quarter','regime']):
                    actual,control = placebo(r.loc[p.index].to_numpy(),p.action.to_numpy())
                    diff.loc[p.index] = np.column_stack((actual,control))
                    mixed += len(p)*int(p.action.nunique()>1)
            own,ctrl = diff.groupby(g.ticker).mean().mean()
            yield dict(branch=branch,h=h,k=k,n=len(g),own=own,placebo=ctrl,advantage=ctrl-own,mixed=mixed)


if __name__=='__main__':
    check = '--check' in sys.argv
    mem.preflight()
    day.early(551,sys.modules[__name__],check)
    prev = pd.read_csv(ROOT/'early_549/validation.csv',float_precision='round_trip')
    got = pd.read_csv(ROOT/'early_551/validation.csv',float_precision='round_trip')
    np.testing.assert_array_equal(prev.control,got.control)
    rows = pd.DataFrame([r for b in ('full','T2019') for r in timing(b)])
    np.testing.assert_allclose(rows.own,got.loc[got.block.str.len()==4,'model'].to_numpy()-
                               got.loc[got.block.str.len()==4,'v0'].to_numpy(),atol=1.e-14,rtol=1.e-12)
    day.save(ROOT/'early_551/timing.csv',rows.to_csv(index=False),check)
