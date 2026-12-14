import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit198',Path('docs/plany/gibrid/proverka/krugi198_200.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def source():
    out={}
    for h,f in [(1,4.),(5,2.),(22,1.)]:
        out[h]=pd.DataFrame({'ticker':['A'],'tp':pd.to_datetime(['2020-03-01']),'date':pd.to_datetime([f'2020-02-{28 if h==1 else 20 if h==5 else 1}']),'rv':[8.],a.BASE:[f]})
    return out


def test_triples_use_same_target_and_clipped_revision_innovations():
    p=a.triples(source());np.testing.assert_allclose(p[['a','b','e']],np.log(2))
    q=source();q[1][a.BASE]=1e6;p=a.triples(q)
    assert p.b.iloc[0]==2 and p.e.iloc[0]==-2


def test_reject_inconsistent_rv_dates_and_duplicates():
    p=source();p[5]['rv']=9.
    with pytest.raises(AssertionError):a.triples(p)
    p=source();p[22]['date']=pd.Timestamp('2020-02-25')
    with pytest.raises(AssertionError):a.triples(p)
    p=source();p[1]=pd.concat([p[1],p[1]])
    with pytest.raises(AssertionError):a.triples(p)


def test_only_complete_intersection_and_strict_maturity():
    p=source();p[22]=p[22].iloc[:0];assert a.triples(p).empty
    p=a.triples(source());q=pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-03-01','2020-03-02','2020-03-02'])})
    x=a.features(p,q,198);np.testing.assert_allclose(x,[[0,0,0],[np.log(2)]*3,[0,0,0]])


def test_products_and_squares_are_averaged_after_transform():
    p=pd.DataFrame({'ticker':['A']*2,'tp':pd.date_range('2020-01-01',periods=2),'a':[1.,-1.],'b':[2.,-2.],'e':[0.,1.]})
    q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-02-01')]})
    np.testing.assert_allclose(a.features(p,q,199),[[2.,-.5,-1.]])
    np.testing.assert_allclose(a.features(p,q,200),[[1.,4.,.5]])


def test_last_22_complete_triples_not_query_rows_and_future_invariant():
    p=pd.DataFrame({'ticker':['A']*25,'tp':pd.date_range('2020-01-01',periods=25),'a':np.arange(25.),'b':0.,'e':0.})
    q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-25')]})
    np.testing.assert_allclose(a.features(p,q,198),[[np.mean(np.arange(2,24)),0,0]])
    changed=p.copy();changed.loc[changed.tp.ge(q.date.iloc[0]),['a','b','e']]=999.
    for n in (198,199,200):np.testing.assert_array_equal(a.features(p,q,n),a.features(changed,q,n))


def test_dividend_is_protected_and_future_target_does_not_change_ridge():
    p=pd.DataFrame({'M':[2.],'w':[.25],'f_harj':[4.],'L':[8.],'C':[3.],'D':[5.]})
    np.testing.assert_allclose(a.old.forecast(p,np.log(2)),[3*(2*(.25*4+.75*8)*2+5)])
    h=pd.MultiIndex.from_product([['A','B'],pd.date_range('2019-01-01',periods=8)],names=['ticker','date']).to_frame(index=False)
    h['tp']=h.date+pd.Timedelta(days=2);h[a.BASE]=1.;h['rv']=np.linspace(1.,2.,len(h));x=np.random.default_rng(42).uniform(size=(len(h),3))
    changed=h.copy();cut=pd.Timestamp('2019-01-06');changed.loc[changed.tp.ge(cut),'rv']=99.
    for k in (5,22,63):
        B,b=a.core.regression(h,x,h,x,k);C,c=a.core.regression(changed,x,changed,x,k);mask=h.date.le(cut)
        np.testing.assert_array_equal(B[mask],C[mask]);np.testing.assert_array_equal(b[mask],c[mask])
