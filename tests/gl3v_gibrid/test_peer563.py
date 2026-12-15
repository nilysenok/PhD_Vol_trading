"""Synthetic K566 exact-date peers and mature-only target classes."""
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import peer563 as p


def history():
    dates=pd.date_range('2015-02-02',periods=4)
    rows=[('A',dates[0],1.,2.,.2),('B',dates[0],2.,8.,4.),('C',dates[0],4.,4.,0.),
          ('A',dates[1],1.,3.,.1),('D',dates[1],2.,2.,0.),
          ('B',dates[2],2.,4.,0.),('C',dates[2],4.,8.,1.),('D',dates[2],2.,5.,1.)]
    rows.extend((name,dates[3],2.,6.,.2) for name in ['A','B','C','D'])
    return pd.DataFrame(rows,columns=['ticker','date','B','rv','jump'])


def test_own_previous_date_and_each_donor_own_scale():
    x=history();v=p.features(x)
    assert v.index.equals(x.index) and list(v.columns)==p.M and len(set(p.M))==6
    assert all(c.startswith('peer563_') for c in p.M)
    expected=[2/16,np.mean(np.log([8.,4.])),np.log(4.)/2,np.log(4.)/2,.5,.25]
    np.testing.assert_allclose(v.iloc[3],expected,atol=1.e-15,rtol=1.e-14)
    # B's previous personal date is day 1, not the immediately preceding market date.
    np.testing.assert_allclose(v.iloc[5],[2/16,np.mean(np.log([2.,4.])),np.log(2.)/2,np.log(2.)/2,.5,.05])
    assert v.iloc[[0,1,2,4]].eq(0.).all().all()
    assert v.iloc[7,0]==1/16 and v.iloc[7,1:].eq(0.).all()


def test_self_excluded_before_any_reduction_and_order_invariant():
    x=history();a=p.features(x)
    changed=x.copy();changed.loc[changed.ticker.eq('B'),['B','rv','jump']]=[1.e100,1.e200,1.e199]
    np.testing.assert_array_equal(a.loc[x.ticker.eq('B')],p.features(changed).loc[x.ticker.eq('B')])
    shuffled=x.sample(frac=1,random_state=563).reset_index(drop=True)
    left=x[['ticker','date']].join(a).set_index(['ticker','date']).sort_index()
    right=shuffled[['ticker','date']].join(p.features(shuffled)).set_index(['ticker','date']).sort_index()
    pd.testing.assert_frame_equal(left,right,check_exact=True)


def test_future_mutation_physical_prefix_and_missing_donors():
    x=history();cut=pd.Timestamp('2015-02-03');a=x[['ticker','date']].join(p.features(x)).set_index(['ticker','date'])
    z=x.copy();z.loc[z.date.ge(cut),['B','rv','jump']]=[1.e4,2.e4,1.e4]
    z=z[z.date.le(cut)].reset_index(drop=True)
    actual=z[['ticker','date']].join(p.features(z)).set_index(['ticker','date'])
    pd.testing.assert_frame_equal(a.loc[actual.index],actual,check_exact=True)
    changed=x.copy();changed.loc[changed.ticker.eq('C')&changed.date.eq(x.date.iloc[0]),'B']=np.nan
    out=p.features(changed);assert out.iloc[3,0]==1/16 and out.iloc[3,1:].eq(0.).all()
    with pytest.raises(ValueError):p.features(pd.concat([x,x.iloc[:1]],ignore_index=True))


def test_irAO_break_donor_and_zero_y():
    x=pd.MultiIndex.from_product([['A','B','IRAO'],pd.date_range(p.BREAK-pd.Timedelta(days=1),periods=3)],names=['ticker','date']).to_frame(index=False)
    x=x.assign(B=1.,rv=2.,jump=.5)
    v=p.features(x)
    query=x.ticker.eq('A')&x.date.eq(p.BREAK+pd.Timedelta(days=1))
    assert v.loc[query,p.M[0]].item()==1/16 and v.loc[query,p.M[1:]].eq(0.).all().all()
    x.loc[x.ticker.eq('B')&x.date.eq(p.BREAK),'rv']=0.;x.loc[x.rv.eq(0),'jump']=0.
    assert p.features(x).loc[query].eq(0.).all().all()


def labels(count=17,h=1,tp='2015-02-02'):
    names=[f'N{i:02}' for i in range(count)]
    return pd.DataFrame(dict(ticker=names,h=h,tp=pd.Timestamp(tp),
        date=pd.Timestamp('2015-01-01')+pd.to_timedelta(np.arange(count)%3,unit='D'),B=1.,jump=.5))


def test_complete_personal_incomplete_unknown_and_shared_tail():
    g=labels();g.loc[0,'jump']=2.
    v=p.classify(g);np.testing.assert_array_equal(v.iloc[0],[0.,1.,0.])
    np.testing.assert_array_equal(v.sum(axis=1),np.maximum(g.jump/g.B-1.,0.))
    incomplete=g.iloc[:2].copy();v=p.classify(incomplete)
    np.testing.assert_array_equal(v.iloc[0],[0.,0.,1.])
    incomplete.loc[1,'jump']=3.;v=p.classify(incomplete)
    np.testing.assert_array_equal(v,[[1.,0.,0.],[2.,0.,0.]])
    # Coincident target dates matter, despite distinct origin dates.
    assert incomplete.date.nunique()==2
    g.loc[16,'B']=np.nan;v=p.classify(g)
    np.testing.assert_array_equal(v.iloc[0],[0.,0.,1.]);assert v.iloc[16].isna().all()


def test_horizons_separate_uniqueness_and_break():
    a=labels(1,h=1);b=labels(1,h=5);b['jump']=4.;g=pd.concat([a,b],ignore_index=True)
    g.loc[0,'jump']=2.;v=p.classify(g)
    np.testing.assert_array_equal(v,[[0.,0.,1.],[0.,0.,3.]])
    with pytest.raises(ValueError):p.classify(pd.concat([g,g.iloc[:1]],ignore_index=True))
    with pytest.raises(ValueError):p.classify(g.assign(tp=g.date))
    g=labels(tp=str(p.BREAK.date()));g.loc[0,'jump']=2.;g.loc[16,['ticker','jump']]=['IRAO',100.]
    v=p.classify(g);assert v.iloc[16].isna().all()
    np.testing.assert_array_equal(v.iloc[0],[0.,0.,1.])


def test_mature_only_inputs_future_labels_cannot_enter_and_order_invariance():
    a=labels(tp='2015-02-02');a.loc[0,'jump']=2.
    b=labels(tp='2015-03-02');b['date']=pd.Timestamp('2015-02-01');b['jump']=50.
    g=pd.concat([a,b],ignore_index=True);cut=pd.Timestamp('2015-02-10')
    def mature(frame):return frame[frame.tp.lt(cut)].copy()
    original=p.classify(mature(g));g.loc[g.tp.ge(cut),'jump']=1000.
    pd.testing.assert_frame_equal(original,p.classify(mature(g)),check_exact=True)
    pd.testing.assert_frame_equal(original,p.classify(g.iloc[:17]),check_exact=True)
    reordered=mature(g).sample(frac=1,random_state=1)
    pd.testing.assert_frame_equal(original.sort_index(),p.classify(reordered).sort_index(),check_exact=True)
