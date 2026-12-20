"""Feasibility of two larger interpolation sets. No coefficient used in any forecast."""
import json
import sys
import numpy as np
import pandas as pd
from . import hull,issue
from .runner import HERE,ref,require,source,score,io


def common(a,v,y):
    mask=y>0
    w=(mask/(17*mask.sum(0)))[mask]
    fact=y[mask]
    bot,top=np.log(a.min(0)[mask]),np.log(a.max(0)[mask])
    mark=np.log(v[mask])
    z=np.log(fact)
    def derivative(c):
        low=bot+c*(mark-bot)
        high=top+c*(mark-top)
        deriv=np.where(z<low,(mark-bot)*(1-np.exp(z-low)),
                       np.where(z>high,(mark-top)*(1-np.exp(z-high)),0.))
        return np.sum(deriv*w)
    def objective(c):
        s=z-np.clip(z,bot+c*(mark-bot),top+c*(mark-top))
        return np.sum((np.expm1(s)-s)*w)
    lo,hi=0.,1.
    for _ in range(55):
        mid=(lo+hi)/2
        if derivative(mid)<0:
            lo=mid
        else:
            hi=mid
    best=objective((lo+hi)/2)
    # A second search over endpoint ratios in the original units.
    r=a[:,mask]/fact
    small,large=r.min(0),r.max(0)
    extra=v[mask]/fact
    def cost(c):
        lower=small**(1-c)*extra**c
        upper=large**(1-c)*extra**c
        value=np.maximum(lower,np.minimum(upper,1.))
        return np.sum(w*(1/value-1+np.log(value)))
    lo,hi=0.,1.
    for _ in range(69):
        l,r=(2*lo+hi)/3,(lo+2*hi)/3
        if cost(l)<cost(r):
            hi=r
        else:
            lo=l
    cross=cost((lo+hi)/2)
    require(abs(best-cross)<1e-11,('COST',best,cross))
    return best,abs(best-cross)


def main():
    for name in ['SCREEN.md','screen.py','hull.csv']:
        ref.frozen(HERE/name)
    a=np.ones((2,6,17))
    y=np.ones((6,17))
    y[0,0]=0
    tests=[(2*a,y,y,0.),(a,3*y+1,y,0.),(a*2,np.full_like(y,8.),np.where(y==0,0,4.),0.)]
    for base,v,f,expected in tests:
        price=np.where(v>0,v,1.)
        assert abs(common(base,price,f)[0]-expected)<1e-12
    raw=hull.assemble()
    table=pd.read_csv(HERE/'hull.csv',float_precision='round_trip')
    domain=source.preflight()[1:]
    files=json.loads((issue.OLD/'FORECAST_RECEIPT.json').read_text())['files']
    rows=[]
    for key,(a,y,digests) in raw.items():
        branch,date,_=key.split('_')
        meta=issue.schedule()[key]
        x,s,outcome,_=source.read(key,meta,domain[0][key],*domain[1:])
        assert io.values_hash(y)==io.values_hash(outcome)
        x=dict(x)
        row=files[key]
        path=issue.OLD/row['file']
        assert ref.digest(path)==row['sha256']
        with np.load(path,allow_pickle=False) as history:
            np.testing.assert_array_equal(history['s'],s)
            x.update(dict(zip(history['rules'],history['forecasts'])))
        pair=table[(table.branch==branch)&(table.block==date)].iloc[0]
        for name in score.CONTROLS:
            v=x[name]
            left,right,_=hull.lower(np.concatenate((a,v[None])),y)
            independent=left+right
            linked,err=common(a,v,y)
            assert independent<=linked+1e-11 and linked<=pair.lower+1e-11
            for grouping,limit in [('free',independent),('shared',linked)]:
                gap=limit-pair.best
                rows.append(dict(branch=branch,block=date,extra=name,kind=grouping,old_gap=pair.least_gap,
                                 gap=gap,possible=int(gap < -1e-12),close=int(abs(gap)<=1e-11),error=err))
        assert [io.values_hash(u) for u in a]==digests
    p=HERE/'screen.csv'
    df=pd.DataFrame(rows)
    assert len(df)==900
    out=df.to_csv(index=False)
    if sys.argv[1:]==['--write']:
        with p.open('x') as stream:
            stream.write(out)
    assert p.read_text()==out
    print('PASS 50 extensions × 18, max error',df.error.max(),'near ties',df.close.sum())


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Specify --write once or no arguments to replay')
    main()
