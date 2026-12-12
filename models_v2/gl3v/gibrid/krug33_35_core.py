"""К36–38: причинные признаки и фиксированная OLS калибровка."""
import numpy as np
import pandas as pd

LAYERS={33:('r1','r5','acc'),34:('tail','share','spread'),35:('mean','median','breadth')}


def features(p,n):
    groups=p.groupby('ticker',sort=False)
    r1=np.log(p.f/groups.f.shift(1))
    if n==33:
        coverage=p.groupby('date').f.transform('count')>=12
        return {'r1':r1.where(coverage),'r5':np.log(p.f/groups.f.shift(5)).where(coverage),
                'acc':(r1-r1.groupby(p.ticker).shift(1)).where(coverage)}
    if n==34:
        by=p.groupby('date').f
        count=by.transform('count')
        median=by.transform('median')
        top=by.transform(lambda x:x.nlargest(3).sum())
        return {'tail':np.log(top/3/median).where(count>=12),
                'share':(top/by.transform('sum')).where(count>=12),
                'spread':np.log(by.transform('max')/median).where(count>=12)}
    out={s:np.full(len(p),np.nan) for s in LAYERS[35]}
    for _,g in p.groupby('date',sort=False):
        values=r1.loc[g.index].to_numpy()
        for position,i in enumerate(g.index):
            other=np.delete(values,position)
            other=other[np.isfinite(other)]
            if len(other)>=11:
                out['mean'][i]=other.mean()
                out['median'][i]=np.median(other)
                out['breadth'][i]=(other>0).mean()-.5
    return out


def regress(p,x):
    x=np.asarray(x,dtype=float)
    y=np.log(p.rv/p.f).to_numpy()
    valid=np.isfinite(x)&np.isfinite(y)
    z=pd.DataFrame({'tp':p.tp,'n':valid.astype(float),
                    'x':np.where(valid,x,0),'y':np.where(valid,y,0),
                    'xx':np.where(valid,x*x,0),'xy':np.where(valid,x*y,0)})
    hist=z.groupby('tp')[['n','x','y','xx','xy']].sum().sort_index()
    end=hist.index.searchsorted(p.date,side='left')
    start=np.maximum(0,end-252)
    prefix=np.vstack([np.zeros(5),hist.to_numpy().cumsum(axis=0)])
    count,sx,sy,sxx,sxy=(prefix[end]-prefix[start]).T
    mx=np.divide(sx,count,out=np.zeros(len(p)),where=count>0)
    my=np.divide(sy,count,out=np.zeros(len(p)),where=count>0)
    var=np.divide(sxx,count,out=np.zeros(len(p)),where=count>0)-mx*mx
    cov=np.divide(sxy,count,out=np.zeros(len(p)),where=count>0)-mx*my
    b=np.clip(np.divide(cov,var,out=np.zeros(len(p)),where=var>1e-14),-1,1)
    a=my-b*mx
    active=(count>=170)&np.isfinite(x)
    signal=np.zeros(len(p))
    signal[active]=np.clip(a[active]+b[active]*x[active],-np.log(2),np.log(2))
    return p.f.to_numpy()*np.exp(signal),signal


def forecasts(p,n):
    p=p.sort_values(['ticker','date']).reset_index(drop=True).copy()
    p['G28']=p.f
    for layer,x in features(p,n).items():
        p[f'x_{layer}']=x
        ctrl=pd.Series(x,index=p.index).groupby(p.ticker).shift(250).to_numpy()
        for suffix,values in [('',x),('_k',ctrl)]:
            p[f'G{n}_{layer}{suffix}'],p[f's_{layer}{suffix}']=regress(p,values)
    return p


def prove_future(p,n,cutoff):
    original=forecasts(p,n)
    other=p.copy()
    other.loc[other.tp.ge(cutoff),'rv']*=17
    other.loc[other.date.gt(cutoff),'f']*=7
    altered=forecasts(other,n)
    cols=['G28']+[f'G{n}_{s}{k}' for s in LAYERS[n] for k in ('','_k')]
    mask=original.date.le(cutoff)
    np.testing.assert_array_equal(original.loc[mask,cols],altered.loc[mask,cols])
