"""Audit exact counterfactuals, replace the missing derived slope column in a separate file."""
import json
import sys
import numpy as np
import pandas as pd
from .contrast import put
from . import issue,influence as inf
from ..waves_1634 import bank


def audit(write):
    folder=inf.OUT
    for name,value in bank.read(folder/'RECEIPT.json')['outputs'].items():
        assert inf.ref.digest(folder/name)==value
    pack=inf.prepare()
    issue.replay(folder,inf.execute,pack)
    meta,lock,store,forecasts,db=pack
    rows=pd.read_csv(folder/'effect.csv',float_precision='round_trip')
    raw=(folder/'EXPOSURE.jsonl').read_text().splitlines()
    assert len(raw)==len(rows)==len(store)==360 and rows.slope_F.isna().all()
    assert np.isfinite(rows.drop(columns=['removed','scheme','slope_F'])).all().all()
    slopes=[]
    seen=set()
    maximum=0.
    for i,(title,name,k,model,label,scheme,h,a,c,slope) in enumerate(store):
        year=int(k.split('_')[1])
        fields=year,model,h,label,scheme
        assert fields not in seen
        seen.add(fields)
        row=rows.iloc[i]
        assert fields==tuple(row[['year','model','h','removed','scheme']])
        assert json.loads(raw[i])==dict(key=title,name=name,count=meta['before']+i+1,forecast=inf.digest(a))
        assert inf.digest(a)==lock[title]['forecasts'][name]
        d=db[k]
        ok=d['y']>0
        assert (ok==ok[:,:1]).all()
        take=ok[:,0]
        y=d['y'][take]
        tail=y>2*d['V'][bank.N.index('L_J')][take]
        f=forecasts[k,model][take]
        s=slope[take]
        r=y/f
        ratio=c[take]/f
        # Independently re-evaluate differences by log-ratio on the common calendar.
        delta=r*(1./ratio-1)+np.log(ratio)
        assert np.isfinite(delta).all() and np.isfinite(s).all()
        check=[delta.mean(),delta[tail].sum()/delta.size,delta[~tail].sum()/delta.size,
               np.exp(np.mean(np.log(ratio))),np.sum(delta.mean(0)<0)]
        error=np.max(abs(np.array(check)-np.array([row.delta,row['tail'],row.rest,row.geo,row.better])))
        assert error<1.e-11
        maximum=max(maximum,error)
        derivative=((1-r)*s).mean()
        eps=1.e-5/max(1.,np.max(abs(s)))
        def value(t):
            return np.mean(r*np.exp(-t*s)+t*s)
        finite=(value(eps)-value(-eps))/(2*eps)
        assert abs(finite-derivative)<1.e-8
        slopes.append(derivative)
    rows['slope_F']=slopes
    assert rows.groupby(['year','model','h','removed']).slope_F.nunique().max()==1
    assert set(rows.scheme)==set('FMN')
    put('sensitivity_checked',rows,write)
    print('PASS 360, exact losses checked, derivatives masked and checked, max error on deltas',maximum)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    audit(bool(sys.argv[1:]))
