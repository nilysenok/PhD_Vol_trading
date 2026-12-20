from unittest.mock import patch
import json
import numpy as np
import pytest
import stage346
from stage346 import liquid,a
from test_s3_310 import uniform
from driver7 import check
import amount346,rules346,peer346


def units(d,raw):
    return raw/np.array([5000 if s=='VTBR' else 1 for s in liquid.o.T])


from test_s3_310 import data,sample
from driver7 import compare


def test_future():
    d=uniform()
    rng=np.random.default_rng(42)
    raw=rng.integers(1,50000,size=d['hour_c'].shape).astype(float)
    base=np.zeros_like(d['k'])
    base[23:,:3]=True
    features,cov=amount346.measure(d,base,units(d,raw),raw,liquid.o.T)
    assert cov['eligible']==base.sum() and cov['scale']
    for cut in (23,65,123):
        changed=raw.copy()
        changed[cut:]*=5000
        alt,_=amount346.measure(d,base,units(d,changed),changed,liquid.o.T)
        for name,f in features.items():
            np.testing.assert_array_equal(f[:cut+1],alt[name][:cut+1])
            assert (f[cut+1:]!=alt[name][cut+1:]).any()
    check(346,dict(d,**features),keys=rules346.LIVE,cuts=(12,22,63,137))


def test_units():
    for value,raw,shift,want in [(100,10000,1,100000000),(5000,1000000,5000,100000000),
                                (.005,1,1,0),(.015,1,1,2),(.025,1,1,2)]:
        assert amount346.units(value,raw,shift)==want
    with pytest.raises(AssertionError):
        amount346.units(10,4.5,1)
    d=uniform()
    raw=np.full_like(d['hour_c'],10000.)
    j=liquid.o.T.index('VTBR')
    raw[:,:,j]*=5000
    base=np.zeros_like(d['k'])
    base[20:]=True
    with pytest.raises(AssertionError):
        amount346.measure(d,base,raw,raw,liquid.o.T)
    features,cov=amount346.measure(d,base,units(d,raw),raw,liquid.o.T)
    assert (features['hourly346'][20:]==200000000).all()


def test_windows():
    x=np.arange(40*9*17).reshape(40,9,17)
    x[:10,0,0]=-1
    x[:11,8,1]=-1
    left,right=rules346.compute(x),peer346.compute(x)
    np.testing.assert_array_equal(left,right)
    assert (left[20,:,0]>0).all() and (left[20,:,1]<0).all()
    assert left[20,2,0]==x[14,2,0]+x[15,2,0]


def example(k,group=False):
    d=uniform()
    z=np.full((len(d['k']),10,17),200000000)
    if group:
        z[22:,2,1]-=1
    else:
        d['hour_k'][22,3:8,0]=False
        z[23:,2,0]-=1
    d['hourly346']=d['other346']=z
    r=np.zeros_like(d['k'])
    r[22:,:2]=True
    return compare(346,d,data(d),(r,r.any(1)),k,(1,1))


def test_group():
    assert example('A',True)['team'][22,:2].tolist()==[True,False]
    assert example('C',True)['team'][22,:2].tolist()==[False,False]
    assert example('J',True)['team'][22,:2].tolist()==[True,False]
    assert example('F',True)['team'][22,:2].all()


def test_history():
    assert example('A')['team'][23,0]
    assert not example('B')['team'][23,0]
    assert example('E')['team'][23,0]
    assert not example('I')['team'][23,0]


def test_guard(tmp_path):
    with stage346.context(),patch.object(liquid.pd,'read_parquet',side_effect=AssertionError) as read:
        assert a.count(346)==1336
        guard=stage346.Local(346,'01',tmp_path,{})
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
    with stage346.context(),patch.object(stage346.s,'ROOT',tmp_path), \
         patch.object(liquid.pd,'read_parquet',side_effect=AssertionError) as read:
        folder=tmp_path/'346'/'01'
        folder.mkdir(parents=True)
        path=folder/'journal.jsonl'
        entry=dict(number=346,event='START',attempt='01',external=a.manifest(346,'01'),
                   files={'views346_01.json':stage346.digest(a.record(346,'01'))})
        path.write_text(json.dumps(entry)+'\n')
        guard=stage346.Local(346,'01',folder,entry)
        def operation(fn):
            with pytest.raises(AssertionError):
                guard.load(None,{})
            with path.open('a') as log:
                print(json.dumps(dict(event='PANEL',last='2021-12-30')),file=log)
            with patch.object(stage346,'digest',return_value=stage346.PANEL), \
                 patch.object(liquid,'prepare',side_effect=RuntimeError('test')):
                guard.load(None,{})
        with patch.object(a,'CURRENT',guard),patch.object(stage346,'pins',return_value={}):
            with pytest.raises(RuntimeError,match='test'):
                guard.use(operation)
            assert not guard.started and not liquid.manifest
            with pytest.raises(AssertionError):
                guard.load(None,{})
        read.assert_not_called()
