from unittest.mock import patch
import json
import numpy as np
import pytest
import stage335
from stage335 import liquid,a
from test_s3_310 import uniform
from driver7 import check
import amount335,rules335,peer335


def units(d,raw):
    return raw/np.array([5000 if s=='VTBR' else 1 for s in liquid.o.T])


def invented():
    d=uniform()
    rng=np.random.default_rng(42)
    raw=rng.integers(1,10000,size=d['hour_c'].shape).astype(float)
    d['hour_c']*=rng.uniform(.96,1.04,size=raw.shape)
    d['hour_o']*=rng.uniform(.96,1.04,size=raw.shape)
    base=np.zeros_like(d['row'][:,None]&d['k'])
    base[22:,:3]=True
    return d,raw,base


def test_future():
    d,raw,base=invented()
    features,cov=amount335.measure(d,base,units(d,raw),raw,liquid.o.T)
    assert cov['eligible']==base.sum() and cov['scale']
    for cut in (22,52,138):
        other=raw.copy()
        other[cut:]=np.nan
        for fn,tag in [(rules335.compute,'rule_'),(peer335.compute,'peer_')]:
            got=fn(d,units(d,other))
            assert not got['ok'][cut+1:].any()
            for k,signal in got.items():
                np.testing.assert_array_equal(signal[:cut+1],features[tag+k][:cut+1])
        chopped={k:x[:cut+1].copy() for k,x in d.items()}
        for name in ('hour_c','hour_o','c'):
            chopped[name][-1]=np.nan
        for key,value in rules335.compute(chopped,raw[:cut+1]).items():
            np.testing.assert_array_equal(value,features['rule_'+key][:cut+1])
    check(335,dict(d,**features),keys=rules335.LIVE,cuts=(12,22,63,137))


def test_units():
    d,raw,base=invented()
    j=liquid.o.T.index('VTBR')
    simple={k:v.copy() for k,v in d.items()}
    for field in ('hour_o','hour_c'):
        simple[field][:,:,j]/=5000
    np.testing.assert_allclose(d['hour_c']*units(d,raw),simple['hour_c']*raw,rtol=1.e-14)
    flags=rules335.compute(d,units(d,raw))
    other=peer335.compute(simple,raw)
    assert all(flags[k][:,j].any() for k in flags)
    for k in flags:
        np.testing.assert_array_equal(flags[k],other[k])
    with pytest.raises(AssertionError):
        amount335.measure(d,base,raw,raw,liquid.o.T)


def test_complete_days():
    d=uniform()
    v=np.full_like(d['hour_o'],10.)
    v[:10,0,0]=np.nan
    v[:11,5,1]=0
    v[20,8,2]=np.nan
    v[21,2,3]=0
    for fn in (rules335.compute,peer335.compute):
        x=fn(d,v)
        assert list(x['ok'][22,:5])==[True,False,False,False,True]
        assert not x['ok'][:22].any()
        assert not any(x[k].any() for k in rules335.LIVE)


def test_conditions():
    d=uniform()
    v=np.full_like(d['hour_o'],10.)
    v[20,:,0]=12
    d['hour_c'][20:22,:,0]=101
    d['hour_c'][20,8,1:]=103
    d['hour_o'][21,0,1]=103
    d['hour_c'][21,8,1]=99
    v[21,6:,1]=20
    d['hour_c'][21,3,2]=102
    v[21,3,2]=100
    for fn in (rules335.compute,peer335.compute):
        z=fn(d,v)
        assert z['A'][22,0] and z['G'][22,0] and not z['D'][22,0]
        assert all(z[k][22,1] for k in 'CFJ')
        assert z['E'][22,2] and not z['B'][22,2] and not z['I'][22,2]


def test_empty():
    d,raw,base=invented()
    raw[21:,:]=np.nan
    with pytest.raises(AssertionError,match='coverage'):
        amount335.measure(d,base,units(d,raw),raw,liquid.o.T)


def test_guard(tmp_path):
    with stage335.context(),patch.object(liquid.pd,'read_parquet',side_effect=AssertionError) as read:
        assert a.count(335)==1020
        guard=stage335.Local(335,'01',tmp_path,{})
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
    with stage335.context(),patch.object(stage335.s,'ROOT',tmp_path), \
         patch.object(liquid.pd,'read_parquet',side_effect=AssertionError) as read:
        folder=tmp_path/'335'/'01'
        folder.mkdir(parents=True)
        path=folder/'journal.jsonl'
        entry=dict(number=335,event='START',attempt='01',external=a.manifest(335,'01'),
                   files={'views335_01.json':stage335.digest(a.record(335,'01'))})
        path.write_text(json.dumps(entry)+'\n')
        guard=stage335.Local(335,'01',folder,entry)
        def operation(fn):
            with pytest.raises(AssertionError):
                guard.load(None,{})
            with path.open('a') as log:
                print(json.dumps(dict(event='PANEL',last='2021-12-30')),file=log)
            with patch.object(stage335,'digest',return_value=stage335.PANEL), \
                 patch.object(liquid,'prepare',side_effect=RuntimeError('test')):
                guard.load(None,{})
        with patch.object(a,'CURRENT',guard),patch.object(stage335,'pins',return_value={}):
            with pytest.raises(RuntimeError,match='test'):
                guard.use(operation)
            assert not guard.started and not liquid.manifest
            with pytest.raises(AssertionError):
                guard.load(None,{})
        read.assert_not_called()
