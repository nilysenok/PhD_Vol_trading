"""Synthetic K563 feature tests; real readers are never called."""
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import mass560 as m, event559, bv558


def test_contract_and_block_coupling():
    assert m.BASE==event559.BASE and m.X=={5:'coupling',22:'mass'} and m.EXTRA[63]==[]
    bits=np.zeros((3,20));f=np.zeros_like(bits)
    for row,levels in [(0,[.1,.2,.3,.4]),(1,[.4,.3,.2,.1])]:
        for k,size in enumerate([1,2,3,4]):
            bits[row,5*k:5*k+size]=1;f[row,5*k:5*k+size]=levels[k]
    result=m.blocks(bits,f)
    assert result[0,-1]>0 and result[1,-1]<0
    np.testing.assert_array_equal(result[2],0.)
    perm=[10,11,12,13,14,0,1,2,3,4,15,16,17,18,19,5,6,7,8,9]
    np.testing.assert_allclose(m.blocks(bits[:,perm],f[:,perm]),result,atol=1.e-16,rtol=1.e-14)
    bits=np.zeros((1,20));bits[0,:3]=1;f=bits*.2
    np.testing.assert_allclose(m.blocks(bits,f),[[.25,.6,.2,0.]],atol=1.e-16)


def bars_sample():
    return pd.DataFrame(dict(timestamp=pd.to_datetime(['2015-02-02 12:00','2015-02-02 12:10',
        '2015-02-03 10:00','2015-02-03 10:10','2015-02-04 10:00']),close=[1.,2.,.25,.5,.5]))


def test_one_return_zero_and_date_edges():
    b=bars_sample();raw=bv558.rebuild(b).reset_index();v=m.masses(b,raw)
    np.testing.assert_array_equal(v[0],[1.,1.,1.])
    np.testing.assert_array_equal(v[2],0.)
    r=np.log([.25/2,.5/.25]);q=r*r
    e=np.maximum(0.,q-np.pi/4*np.abs(r)*np.abs(r[::-1]))
    np.testing.assert_allclose(v[1],[q[0]/q.sum(),np.sum((q/q.sum())**2),np.sum((e/e.sum())**2)])
    raw2=raw.copy();raw2.loc[1,'jump']=0.
    assert m.masses(b,raw2)[1,-1]==0.
    with pytest.raises(ValueError):m.masses(b,raw.iloc[1:])


def panel():
    x=pd.MultiIndex.from_product([['IRAO','OTHER'],pd.bdate_range('2014-11-03','2015-03-16')],names=m.KEY).to_frame(index=False)
    j=np.arange(len(x));x['rv']=1+.1*np.sin(j);x['jump']=.05*(j%3)
    good=x.rv.mask(x.ticker.eq('IRAO')&x.date.eq(m.BREAK))
    x['B']=good.groupby(x.ticker).transform(lambda a:a.shift().rolling(22).mean())
    return x


def test_strict_source_date_prefix_and_current_future_mutation():
    p=panel();shape=np.arange(len(p)*3).reshape(-1,3)/1000
    def get(x,a):return x[m.KEY].join(m.features(x,a)).set_index(m.KEY)
    original=get(p,shape);cut=pd.Timestamp('2015-02-24')
    keep=p.date.le(cut).to_numpy();changed=p.copy();future=p.date.ge(cut)
    changed.loc[future,'rv']=100.;changed.loc[future,'jump']=0.
    other=shape.copy();other[future]=999.
    truncated=changed[keep].reset_index(drop=True)
    result=get(truncated,other[keep])
    pd.testing.assert_frame_equal(original.loc[result.index],result,check_exact=True)
    for name,g in p.groupby('ticker'):
        i=g.index[g.date.eq(cut)][0];prev=g.index[g.date.lt(cut)][-1]
        np.testing.assert_array_equal(original.loc[(name,cut),m.EXTRA[22]+['mass']],shape[prev])


def test_break_and_other_names_do_not_change_personal_features():
    p=panel();shape=np.zeros((len(p),3));original=m.features(p,shape)
    excluded=p.ticker.eq('IRAO')&p.date.gt(m.BREAK)&p.date.le(m.BREAK+pd.Timedelta(days=20))
    assert original.loc[excluded].isna().all().all()
    changed=p.copy();changed.loc[changed.ticker.eq('OTHER'),'jump']=0.
    out=m.features(changed,shape)
    pd.testing.assert_frame_equal(original.loc[p.ticker.eq('IRAO')],out.loc[p.ticker.eq('IRAO')],check_exact=True)
    bad=p.copy();bad.loc[bad.ticker.eq('IRAO')&bad.date.eq(m.BREAK+pd.Timedelta(days=1)),'B']=1.
    with pytest.raises(ValueError):m.features(bad,shape)


def test_fraction_scale_and_constant_features():
    p=panel();shape=np.zeros((len(p),3));a=m.features(p,shape)
    scaled=p.copy();scaled[['rv','jump','B']]*=7.
    b=m.features(scaled,shape)
    np.testing.assert_allclose(a.drop(columns='log_scale'),b.drop(columns='log_scale'),atol=1.e-15,rtol=1.e-12,equal_nan=True)
    np.testing.assert_allclose((b.log_scale-a.log_scale).dropna(),np.log(7.))
    p['jump']=0.;z=m.features(p,shape)
    np.testing.assert_array_equal(z.loc[p.B.notna(),['coupling','mass',*m.EXTRA[5]]],0.)


def test_prepare_rejects_bad_end_before_any_reader(monkeypatch):
    m.prepare.cache_clear()
    def forbidden(*args,**kw):raise AssertionError('no I/O')
    monkeypatch.setattr(m.audit,'matrix',forbidden)
    with pytest.raises(ValueError):m.prepare('2026-03-02')
    with pytest.raises(ValueError):m.prepare('2016-12-30')


def test_tail_identity_for_documented_edge_cases():
    for d in [np.array([.1,.5,1.]),np.array([1.2,2.,4.]),np.array([.2,2.,5.])]:
        tail=d>1;prob=tail.mean();excess=(d[tail]-1).mean() if tail.any() else 0.
        assert d.clip(max=1).mean()+prob*excess==pytest.approx(d.mean())


def test_prepare_sha_and_targets_with_mocked_sources(monkeypatch):
    m.prepare.cache_clear();end='2016-12-31'
    b=pd.DataFrame(dict(timestamp=pd.bdate_range('2015-02-02',periods=35)+pd.Timedelta(hours=12),
                        open=np.exp(np.arange(35)/100),close=np.exp(np.arange(35)/100)))
    raw=bv558.rebuild(b).reset_index().drop(columns='c');raw.insert(0,'ticker','SYNTHETIC')
    raw=raw[['ticker','date','rv','jump','bv']]
    x=raw.copy();x['B']=x.rv.shift().rolling(22).mean()
    z=x[m.KEY].iloc[:-1].copy();z['tp']=x.date.iloc[1:].to_numpy();z['y']=x.rv.iloc[1:].to_numpy()
    refs=pd.DataFrame([dict(end=end,ticker='SYNTHETIC',source_sha=m.audit.digest(raw),sha256=m.audit.digest(b))])
    monkeypatch.setattr(m.audit,'matrix',lambda e:raw.copy())
    monkeypatch.setattr(m.audit,'read',lambda t,e:b.copy())
    monkeypatch.setattr(m.pd,'read_csv',lambda path:refs.copy())
    monkeypatch.setattr(m.mem,'prepare',lambda e:(x.copy(),z.copy(),None))
    first,pairs,_=m.prepare(end)
    assert first.index.equals(x.index) and pairs.observed.eq(pairs.y).all()
    np.testing.assert_array_equal(pairs.jump,raw.jump.iloc[1:])
    m.prepare.cache_clear();refs.loc[0,'sha256']='changed'
    with pytest.raises(ValueError,match='A558 changed'):m.prepare(end)
    m.prepare.cache_clear()
