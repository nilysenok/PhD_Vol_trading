"""К34: систематическая и индивидуальная инновации."""
import numpy as np
import pandas as pd

LAYERS=('ob','ind','sum')


def asof_values(rows, history, column):
    ordered=history.sort_values('tp')
    end=ordered['tp'].searchsorted(rows['date'],side='left')-1
    result=np.zeros(len(rows))
    active=end>=0
    result[active]=ordered[column].to_numpy()[end[active]]
    return result


def signals(p):
    source=p[['ticker','tp','rv','f']].copy()
    source['u']=np.log(source.rv/source.f)
    common=source.groupby('tp')['u'].agg(['median','count'])
    common=common.loc[common['count']>=12].sort_index()
    common['smooth']=common['median'].ewm(halflife=22,adjust=True,min_periods=22).mean().fillna(0)
    market=asof_values(p,common.reset_index(),'smooth')
    individual=np.zeros(len(p))
    source=source.merge(common[['median']],on='tp',how='inner',validate='many_to_one')
    source['e']=source.u-source['median']
    for ticker,rows in p.groupby('ticker',sort=False):
        history=source.loc[source.ticker.eq(ticker)].sort_values('tp').copy()
        n=np.minimum(np.arange(1,len(history)+1),170)
        history['smooth']=history.e.ewm(halflife=22,adjust=True,min_periods=22).mean().fillna(0)*n/(n+170)
        individual[rows.index]=asof_values(rows,history,'smooth')
    return dict(ob=market,ind=individual,sum=market+individual)


def jensen(p,b):
    ratio=pd.DataFrame({'tp':p.tp,'ratio':p.rv/b})
    hist=ratio.groupby('tp').ratio.agg(['sum','count']).sort_index()
    end=hist.index.searchsorted(p.date,side='left')
    start=np.maximum(0,end-252)
    prefix=np.vstack([np.zeros(2),hist[['sum','count']].to_numpy().cumsum(axis=0)])
    total,n=(prefix[end]-prefix[start]).T
    return np.where(n>=170,(total+170)/(n+170),1)


def forecasts(p):
    p=p.sort_values(['ticker','date']).reset_index(drop=True).copy()
    p['G28']=p.f
    for layer,s in signals(p).items():
        p[f's_{layer}']=s
        ctrl=pd.Series(s,index=p.index).groupby(p.ticker).shift(250).fillna(0).to_numpy()
        for suffix,signal in [('',s),('_k',ctrl)]:
            b=p.f.to_numpy()*np.exp(signal)
            k=jensen(p,b)
            p[f'k_{layer}{suffix}']=k
            p[f'G31_{layer}{suffix}']=b*k
    return p


def prove_future(p,cutoff):
    original=forecasts(p)
    other=p.copy()
    other.loc[other.tp.ge(cutoff),'rv']*=17
    other.loc[other.date.gt(cutoff),'f']*=7
    altered=forecasts(other)
    cols=['G28']+[f'G31_{s}{k}' for s in LAYERS for k in ('','_k')]
    mask=original.date.le(cutoff)
    np.testing.assert_array_equal(original.loc[mask,cols],altered.loc[mask,cols])
