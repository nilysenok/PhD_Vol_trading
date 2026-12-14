"""Раздельные временные блоки и статистики К520."""
import hashlib
import pandas as pd
import numpy as np
from registered import HERE
from memory import pairs,predict,fit,TICKERS,K,H
from krug513 import loss


def early(reader):
    rows=[]
    diagnostics=[]
    inputs=[]
    fitted=[]
    for branch,year in [('full',2016),('T2019',2018)]:
        raw=reader(f'{year}-12-31')
        sha=hashlib.sha256(pd.util.hash_pandas_object(raw,index=False).to_numpy().tobytes()).hexdigest()
        inputs.append(dict(branch=branch,n=len(raw),min_date=raw.date.min(),max_date=raw.date.max(),sha256=sha))
        p=pairs(raw)
        blocks=list(pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]
        for b in blocks:
            start,end=b.start_time,b.end_time.normalize()
            model=fit(p,start)
            assert model['max_tp']<start
            fitted.append(dict(branch=branch,block=str(b),n=model['n'],zeros=model['zeros'],max_tp=model['max_tp']))
            q=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.isin(H)].copy()
            X,V=predict(q,model)
            q['V']=V
            for j,k in enumerate(K):
                q['estimate']=X[:,j]
                for h in H:
                    x=q.loc[q.h.eq(h)&q.rv.gt(0)]
                    assert (x.estimate>0).all()
                    def score(name):
                        return x.assign(loss=loss(x.rv,x[name])).groupby('ticker').loss.mean().mean()
                    base,estimate=score('B'),score('estimate')
                    rows.append(dict(branch=branch,block=str(b),h=h,k=k,n=len(x),names=x.ticker.nunique(),
                                     zeros=int((q.h.eq(h)&q.rv.eq(0)).sum()),base=base,model=estimate,
                                     delta=estimate-base,control=score('V')))
            if str(b)==str(year):
                for h in H:
                    for ticker in TICKERS:
                        key=ticker,h
                        beta,a=model['parameters'][key]
                        diagnostics.append(dict(branch=branch,h=h,ticker=ticker,**model['stats'][key],
                           **{f'beta{k}':v for k,v in zip(K,beta)},**{f'a{k}':v for k,v in zip(K,a)}))
            print(branch,b,model['max_tp'],flush=True)
    for name,records in [('validation',rows),('diagnostics',diagnostics),('INPUTS',inputs),('FITS',fitted)]:
        pd.DataFrame(records).to_csv(HERE/(name+'.csv'),index=False)
