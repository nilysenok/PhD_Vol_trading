"""Recalculate the same values with elementwise sums for scalar products. No new scores."""
import numpy as np
import pandas as pd
import krug570 as m
from compare570 import COEFF,read
import time

def slope(q,r,d,t):
    v=r*np.exp(-d*q)
    assert np.isfinite(v).all() and np.isfinite(q).all()
    g=(q*(1-v)).sum()+22*(d-t)
    h=22+(q*q*v).sum()
    assert np.isfinite([g,h]).all() and h>=22
    return g,h

def main():
    m.slope=slope
    m.FINAL_APPROVED=True
    m.previous=m.old.load('krug507')
    seen=[];z=0
    for period in ('full','T2019','extended'):
        for h in m.H:
            for rule,p in m.forecasts(period,h).items():
                name='H570_'+rule
                for c in ('x1','x2','x3','b1','b2','b3','B',name):
                    assert np.isfinite(p[c]).all()
                path=m.DATA/f'krug_570/{name}_{period}_h{h}.parquet'
                while not path.exists():time.sleep(2)
                saved=m.old.compact519.read(path)
                row=dict(period=period,h=h,rule=rule,n=len(p))
                for c in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[c].to_numpy()-saved[c].to_numpy())
                    assert np.isfinite(delta).all()
                    lim=1.e-14+1.e-12*abs(saved[c].to_numpy())
                    z+=int((delta>lim).sum())
                    row[c if c!=name else 'forecast']=delta.max()
                seen.append(row)
            print('strict',period,h,'total exceptions',z,flush=True)
    stats=pd.DataFrame(seen)
    stats.to_csv(m.ROOT/'proverka/STRICT_570.csv',index=False,mode='x')
    print(stats.n.sum(),stats.iloc[:,4:].max(),flush=True)
    own=pd.DataFrame(m.COEF).drop_duplicates(COEFF).set_index(COEFF).sort_index()
    initial=m.ROOT/'proverka/COEF_570.csv'
    while not initial.is_file():time.sleep(3)
    ref=read(initial).drop_duplicates(COEFF).set_index(COEFF).sort_index()
    pd.testing.assert_index_equal(own.index,ref.index)
    cols=['prior']+[f'b{i}' for i in range(17)]
    for key in cols:np.testing.assert_allclose(own[key],ref[key],atol=1.e-14,rtol=1.e-12)
    print('strict vs first own COEF',len(own),abs(own[cols]-ref[cols]).max().max())
    assert z==0
    print('PASS strict rerun')
if __name__=='__main__':main()
