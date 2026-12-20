from unittest.mock import patch
import json
import numpy as np
import pytest
import stage341
from stage341 import liquid,a
from test_s3_310 import uniform
from driver7 import check
import amount341,rules341,peer341


def units(d,raw):
    return raw/np.array([5000 if s=='VTBR' else 1 for s in liquid.o.T])


def invented():
    d=uniform()
    rng=np.random.default_rng(42)
    raw=rng.integers(1,10000,size=d['hour_c'].shape).astype(float)
    d['hour_c']*=rng.uniform(.96,1.04,size=raw.shape)
    d['hour_o']*=rng.uniform(.96,1.04,size=raw.shape)
    base=np.zeros_like(d['row'][:,None]&d['k'])
    base[23:,:3]=True
    d['c']=d['hour_c'][:,-1].copy()
    j=liquid.o.T.index('VTBR')
    d['c'][0:23]=100.
    d['hour_c'][21:23,:,j]=105.
    d['hour_o'][21:23,:,j]=100.
    d['c'][21:23,j]=105.
    d['c'][1,j]=90.
    raw[21:23,:,j]=100.
    return d,raw,base


def test_future():
    d,raw,base=invented()
    features,cov=amount341.measure(d,base,units(d,raw),raw,liquid.o.T)
    assert cov['eligible']==base.sum() and cov['scale']
    for cut in (23,52,138):
        other=raw.copy()
        other[cut:]=np.nan
        for fn,tag in [(rules341.compute,'rule_'),(peer341.compute,'peer_')]:
            got=fn(d,units(d,other))
            assert not got['ok'][cut+1:].any()
            for k,signal in got.items():
                np.testing.assert_array_equal(signal[:cut+1],features[tag+k][:cut+1])
        chopped={k:x[:cut+1].copy() for k,x in d.items()}
        for name in ('hour_c','hour_o','c'):
            chopped[name][-1]=np.nan
        for key,value in rules341.compute(chopped,raw[:cut+1]).items():
            np.testing.assert_array_equal(value,features['rule_'+key][:cut+1])
    check(341,dict(d,**features),keys=rules341.LIVE,cuts=(12,22,63,137))


def test_units():
    d,raw,base=invented()
    j=liquid.o.T.index('VTBR')
    simple={k:v.copy() for k,v in d.items()}
    for field in ('hour_o','hour_c'):
        simple[field][:,:,j]/=5000
    simple['c'][:,j]/=5000
    np.testing.assert_allclose(d['hour_c']*units(d,raw),simple['hour_c']*raw,rtol=1.e-14)
    flags=rules341.compute(d,units(d,raw))
    other=peer341.compute(simple,raw)
    assert all(flags[k][:,j].any() for k in flags)
    for k in flags:
        np.testing.assert_array_equal(flags[k],other[k])
    with pytest.raises(AssertionError):
        amount341.measure(d,base,raw,raw,liquid.o.T)


def test_complete_days():
    d=uniform()
    v=np.full_like(d['hour_o'],10.)
    v[:20,0,0]=np.nan
    d['fresh'][0,1]=False
    v[21,8,2]=np.nan
    v[22,2,3]=0
    for fn in (rules341.compute,peer341.compute):
        x=fn(d,v)
        assert list(x['ok'][23,:5])==[True,False,False,False,True]
        assert not x['ok'][:23].any()
        assert not x['A'].any() and not x['B'].any() and not x['C'].any()
        assert x['G'][23,0]
    d['fresh'][0,9:]=False
    assert not rules341.compute(d,v)['ok'][23].any()


def test_conditions():
    d=uniform()
    v=np.full_like(d['hour_o'],10.)
    d['hour_c'][22,8,0]=110
    d['hour_c'][21,0,0]=110
    d['hour_c'][22,8,1]=90
    d['c'][22]=d['hour_c'][22,8]
    for fn in (rules341.compute,peer341.compute):
        z=fn(d,v)
        assert all(z[k][23,0] for k in 'ADG')
        assert all(z[k][23,1] for k in 'BEICFJ')
        assert not z['A'][23,1]
    v[22,8,0]=30
    d['hour_c'][21,2,1]=90
    for fn in (rules341.compute,peer341.compute):
        z=fn(d,v)
        assert not z['A'][23,0] and z['D'][23,0]
        assert not z['I'][23,1] and z['J'][23,1]


def test_empty():
    d,raw,base=invented()
    raw[21:,:]=np.nan
    with pytest.raises(AssertionError,match='coverage'):
        amount341.measure(d,base,units(d,raw),raw,liquid.o.T)


def test_guard(tmp_path):
    with stage341.context(),patch.object(liquid.pd,'read_parquet',side_effect=AssertionError) as read:
        assert a.count(341)==1194
        guard=stage341.Local(341,'01',tmp_path,{})
        with pytest.raises(AssertionError):
            guard.load(None,{})
        with patch.object(a,'CURRENT',guard):
            with pytest.raises(AssertionError):
                guard.load(None,{})
        with pytest.raises(ValueError):
            liquid.prepare(None,None)
        with patch.dict(liquid.manifest,started=False):
            with pytest.raises(ValueError):
                liquid.prepare(None,None)
        read.assert_not_called()


def test_finish(tmp_path):
    with stage341.context(),patch.object(stage341.s,'ROOT',tmp_path), \
         patch.object(liquid.pd,'read_parquet',side_effect=AssertionError) as read:
        folder=tmp_path/'341'/'01'
        folder.mkdir(parents=True)
        path=folder/'journal.jsonl'
        entry=dict(number=341,event='START',attempt='01',external=a.manifest(341,'01'),
                   files={'views341_01.json':stage341.digest(a.record(341,'01'))})
        path.write_text(json.dumps(entry)+'\n')
        guard=stage341.Local(341,'01',folder,entry)
        def operation(fn):
            with pytest.raises(AssertionError):
                guard.load(None,{})
            with path.open('a') as log:
                print(json.dumps(dict(event='PANEL',last='2021-12-30')),file=log)
            with patch.object(stage341,'digest',return_value=stage341.PANEL), \
                 patch.object(liquid,'prepare',side_effect=RuntimeError('test')):
                guard.load(None,{})
        with patch.object(a,'CURRENT',guard),patch.object(stage341,'pins',return_value={}):
            with pytest.raises(RuntimeError,match='test'):
                guard.use(operation)
            assert not guard.started and not liquid.manifest
            with pytest.raises(AssertionError):
                guard.load(None,{})
        read.assert_not_called()
