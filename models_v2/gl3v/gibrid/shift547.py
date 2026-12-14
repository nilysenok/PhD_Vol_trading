"""K550. Distinguish frequency, conditional response and extrapolation."""
import sys
import numpy as np
import pandas as pd
from . import krug546_548 as order
from .krug546_548 import day, mix, K, ROOT, spell, FEATURES, prepare

EXTRA = ('trust.csv',)
BLOCK = pd.Timedelta(days=126)


def cells(w):
    a,b,c,d,_ = w.T
    return 2*(a+b-5/22>1.e-12).astype(int)+(a/(a+b)-c/(c+d)>1.e-12)


def frequencies(c,recent):
    counts = np.bincount(c,minlength=4)
    if len(c)<44 or recent.sum()<22:
        return np.ones(len(c)),counts
    mass = (np.bincount(c[recent],minlength=4)+1)/(counts+1)
    w = mass[c]
    return w/w.mean(),counts


def support(x,grid):
    sq = np.zeros((len(x),len(grid)))
    for j in range(x.shape[1]):
        sq += (x[:,None,j]-grid[None,:,j])**2
    return np.exp(-.5*sq)


def grid_info(x,control):
    idx = np.arange(len(x)-1,-1,-22) if len(x)>=22 else np.empty(0,dtype=int)
    grid = x[idx]
    constant = 0.
    if len(idx) and control:
        dist = support(x,grid)
        dist[abs(np.arange(len(x))[:,None]-idx)<22] = 0.
        s = dist.sum(axis=1)
        constant = np.mean(s/(s+1))
    return grid,constant


def overlap(a,b):
    ca,cb = np.bincount(a,minlength=4),np.bincount(b,minlength=4)
    mass = np.minimum(ca,cb)
    return mass,mass[a]/ca[a],mass[b]/cb[b]


def drift(c,z,r,left):
    mass,u,v = overlap(c[left],c[~left])
    if mass.sum()<22:
        return 0.,0.,0,0.
    def scaled(mask,w):
        mean = np.average(z[mask],weights=w)
        y = r[mask]
        avg = np.average(y,weights=w)
        return mean,z[mask]-mean,y/avg if avg else None
    _,a,ya = scaled(left,u)
    center,b,yb = scaled(~left,v)
    if ya is None or yb is None:
        return 0.,0.,0,0.
    gamma = mix.scale.root(a,ya,u,int(mass.sum()))
    gain = (v*(yb*np.expm1(-gamma*b)+gamma*b)).sum()
    if gain>=-1.e-12:
        return 0.,gain,0,0.
    mask = int((2**np.flatnonzero(mass)).sum())
    return gamma,gain,mask,center


def past(g,h,old,cut):
    if old is None or old[2][0]<22:
        return 0.,0.,0,0.
    mid = cut-BLOCK
    valid = ((g.date>=mid-BLOCK)&(g.tp<mid))|(g.date>=mid)
    b = g[valid]
    p,width,(_,norm,_,_,fits) = old
    d = mix.baseline(b,h,p,width)[1]
    ok,w,_ = mix.profile(b)
    score = order.product(order.transform(w,norm),fits[1][0])
    ratio = b.y.to_numpy()[ok]/(d[ok]*np.exp(score))
    return drift(cells(w),score,ratio,b.date.lt(mid).to_numpy()[ok])


def fit(data,cut,control=False):
    stat,tasks = order.fit(data,cut)
    old = order.fit(data,cut-2*BLOCK)[1]
    z = data[1]
    result = {}
    for key,g in z[(z.tp<cut)&~z.drop_train].groupby(['h','ticker']):
        h,t = key
        p,width,params = tasks[key]
        n,norm,_,_,fits = params
        g = g.sort_values('date')
        ok,w,_ = mix.profile(g)
        assert len(w)==n
        x = order.transform(w,norm)
        wt,counts = frequencies(cells(w),g.date.ge(cut-BLOCK).to_numpy()[ok])
        if n<44 or np.all(wt==1.):
            beta,pg = fits[1]
        else:
            d = mix.baseline(g,h,p,width)[1]
            beta,pg = order.joint(x,g.y.to_numpy()[ok]/d[ok],wt,3.e-13)
        info = n*n/np.dot(wt,wt) if n else 0.
        prev = old.get(key)
        gamma,gain,mask,center = past(g,h,prev,cut) if n>=22 else (0.,0.,0,0.)
        prior = (prev[2][1],prev[2][-1][1][0]) if mask else None
        result[key] = (tasks[key],beta,pg,counts,info,prior,(gamma,gain,mask,center),
                       grid_info(x,control))
    return stat,result


def adjust(q,h,model,control=False):
    stat,result = model
    out = pd.DataFrame(index=q.index,columns=[0,'v0',*K,*[f'd{k}' for k in K]],dtype=float)
    rows = []
    for t,g in q.groupby('ticker'):
        ok,w,_ = mix.profile(g)
        if (h,t) not in result:
            c = spell.baseline(g,h,stat[h].loc[t,22])[1]
            d = c.copy()
            n = 0
        else:
            (p,width,params),beta,pg,counts,eff,prior,move,(grid,constant) = result[h,t]
            c,d = mix.baseline(g,h,p,width)
            n,norm,_,_,fits = params
        out.loc[g.index,0] = c
        out.loc[g.index,'v0'] = d
        j = d.copy()
        local = np.zeros(len(w))
        if n>=22:
            x = order.transform(w,norm)
            v = order.product(x,fits[1][0])
            j[ok] *= np.exp(v)
            cell = cells(w)
            freq = np.where(counts[cell]>0,order.product(x,beta),0.)
            gamma,gain,mask,center = move
            corr = np.zeros(len(w))
            if prior is not None:
                raw = order.product(order.transform(w,prior[0]),prior[1])
                corr = np.where((mask>>cell)&1,gamma*(raw-center),0.)
            s = support(x,grid).sum(1)
            local = s/(s+1)
            aux = eff,gamma,local.mean() if len(w) else 0.
        else:
            v = freq = corr = local
            aux = n,0.,0.
        def harmonic(lam):
            return d[ok]/(1+lam*np.expm1(-v))
        values = (d[ok]*np.exp(freq),j[ok]*np.exp(corr),harmonic(local))
        for k,sub,a in zip(K,values,aux):
            f = d.copy()
            f[ok] = sub
            out.loc[g.index,k] = f
            out.loc[g.index,f'd{k}'] = j
            rows.append(dict(h=h,ticker=t,k=k,n=n,available=int(ok.sum()),
                             changed=int((abs(np.log(sub/j[ok]))>1.e-12).sum()),aux=a))
        if control:
            for label,lam in [('constant',constant if n>=22 else 0.),
                              ('count',len(grid)/(1+len(grid)) if n>=22 else 0.)]:
                f = d.copy()
                f[ok] = harmonic(lam)
                out.loc[g.index,label] = f
    return out,rows


def trust(branch):
    year = day.VAL[branch]
    data = prepare(f'{year}-12-31')
    cut = pd.Timestamp(year,1,1)
    model = fit(data,cut,True)
    z = data[1]
    for h,g in z[(z.date>=cut)&(z.tp.dt.year==year)&(z.y>0)].groupby('h'):
        v = adjust(g,h,model,True)[0]
        scores = [day.decompose(g,v[k])['total'] for k in (63,'constant','count')]
        yield [branch,h,len(g),*scores]


if __name__=='__main__':
    check = '--check' in sys.argv
    order.preflight()
    day.early(547,sys.modules[__name__],check)
    rows = [r for branch in ('full','T2019') for r in trust(branch)]
    frame = pd.DataFrame(rows,columns=['branch','h','n','local','constant','count'])
    day.save(ROOT/'early_547/trust.csv',frame.to_csv(index=False),check)
    a,b = [pd.read_csv(ROOT/f'early_{n}/validation.csv',float_precision='round_trip') for n in (546,547)]
    cols = ['branch','block','h','k','n','control','v0']
    pd.testing.assert_frame_equal(a[cols],b[cols],check_exact=True)
    ref = np.repeat(a[a.k==22].model.to_numpy(),3)
    np.testing.assert_array_equal(b.diagonal,ref)
