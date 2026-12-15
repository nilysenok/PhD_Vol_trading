"""Audit only the disabled early LKOH projection. No new decision or forecast."""
from fractions import Fraction
import sys
import pandas as pd
import numpy as np
from . import surprise590 as r


def audit():
    end = '2016-12-31'
    axis = r.prepare(end)[0]
    q = axis.loc[(axis.ticker=='LKOH')&axis.date.between('2015-01-01','2015-03-31')
                 &axis.B.notna(),r.KEY+r.FEATURES]
    src = r.raw.trained(end,pd.Timestamp('2015-01-01'))
    preds,_ = r.raw.adjust(q,22,src)
    z = r.inputs(q,preds,63)
    assert len(z)==3
    mask,ready,g = r.kernel.projection(r.design(z),z.x.to_numpy())
    assert mask==5 and not ready
    ref = pd.read_csv(r.ROOT/'early_590/PROJ.csv',float_precision='round_trip')
    target = ref.query("cut=='2015-04-01' and h==22 and k==63 and ticker=='LKOH'").iloc[0]
    assert g[2]==target.g2
    w = list(map(Fraction,z.w2))
    x = list(map(Fraction,z.x))
    cov = lambda u,v: 3*sum(a*b for a,b in zip(u,v))-sum(u)*sum(v)
    b = cov(w,x)/cov(w,w)
    assert abs(float(b)-g[2])<1.e-14
    out = q.loc[z.index,['date','total_up','donors','B','early5','early22']].copy()
    out = out.assign(P=preds.loc[z.index,63],T=preds.loc[z.index,'d63'],
                     x=z.x,w2=z.w2,g2=g[2],exact_g2=float(b))
    return out.to_csv(index=False)


if __name__=='__main__':
    data = audit()
    path = r.ROOT/'g006/knowledge/INACTIVE590.csv'
    if '--check' in sys.argv:
        assert data.encode()==path.read_bytes()
    else:
        with path.open('x') as out:
            out.write(data)
    print(data)
