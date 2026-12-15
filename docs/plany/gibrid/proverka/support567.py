"""K570 independent support only. No evaluation data."""
import pandas as pd
import numpy as np
import krug567 as m

def main():
    m.EARLY_APPROVED=True
    own=[]
    for end,year in [('2016-12-31',2016),('2018-12-31',2018)]:
        raw=m.read_raw(end)
        p=m.pairs(raw)
        dates=pd.date_range('2015-01-01',f'{year}-01-01',freq='QS')
        s=p[p.date.ge(m.START)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(m.BAD))]
        for cut in dates:
            sample=s[s.tp<cut]
            for (h,t),z in sample.groupby(['h','ticker']):
                c=m.old.payload(z)
                for k in m.K:
                    ready=np.isfinite(z[list(m.WK[k])+[f'x{k}',f't{k}']]).all(1)
                    own.append(dict(cut=str(cut.date()),h=h,ticker=t,n=len(z),k=k,eligible=int(ready.sum()),active=bool(c and c['c']>0 and ready.sum()>=22)))
    keys=['cut','h','ticker','k']
    x=pd.DataFrame(own).drop_duplicates().set_index(keys,verify_integrity=True).sort_index()
    y=pd.read_csv(m.ROOT/'early_567/COEF.csv')
    b=y.loc[~y.active]
    assert b[[f'b{i}' for i in range(17)]].isna().all().all()
    assert y.groupby(keys).size().eq(3).all()
    actual=y[keys+['n','eligible','active']].drop_duplicates().set_index(keys,verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(x,actual)
    print('PASS',len(x),'support sets',len(y),'models',len(b),'inactive')
    print(b.groupby(['cut','k']).eligible.agg(['min','max','count']))
if __name__=='__main__':main()
if __name__=='__main__':
    from compare567 import OUT,read,COEFF,KEY
    v=read(OUT/'unbounded.csv').set_index(KEY).sort_index()
    ref=read(OUT.parent/'early_566/unbounded.csv').set_index(KEY).sort_index()
    pd.testing.assert_frame_equal(v,ref,check_exact=True)
    print('V exact',len(v))
    key=COEFF
    a=read(OUT/'coef.csv').drop_duplicates(key).set_index(key).sort_index()
    b=read(m.ROOT/'early_567/COEF.csv').set_index(key).sort_index()
    d=b.loc[b.active].copy()
    pd.testing.assert_index_equal(a.index,d.index)
    for k,j in [(5,12),(22,12),(63,15)]:
        rows=(a.index.get_level_values('model')!='V')&(a.index.get_level_values('k')==k)
        np.testing.assert_array_equal(np.sign(a.loc[rows,f'b{j}']),np.sign(d.loc[rows,f'b{j}']))
    s=b.reset_index();s=s[s.model!='V'].copy()
    s['delta']=np.where(s.k.eq(63),s.b15,s.b12)
    assert s.delta.notna().equals(s.active)
    g=s.groupby(['cut','h','k','model']).delta.agg(active='count',zero=lambda v:v.eq(0).sum(),plus=lambda v:v.gt(0).sum(),minus=lambda v:v.lt(0).sum())
    g.to_csv(OUT.parent/'DELTA_SIGNS_567.csv',mode='x')
    print(g.loc[['2016-01-01','2018-01-01']].groupby(['cut','k','model']).sum())
