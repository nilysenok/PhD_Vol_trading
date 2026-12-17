"""Invented-only841 selected-label join, policy issue/support and serialization."""
from unittest.mock import patch
import argparse
import json
import numpy as np
from models_v2.gl3v.gibrid import options_head_io841 as io,options_head_issue841 as issuing
from models_v2.gl3v.gibrid.options_fit841 import fit


def check():
    n=30; active=np.arange(9); s=np.arange(np.datetime64('2015-02-01'),np.datetime64('2015-03-03'))
    z=np.zeros((n,17,3)); z[:,9:]=np.nan
    arrays=dict(active=active,s=s,civil_s=s.copy(),query_civil_index=np.arange(n))
    for prefix in ('query','civil'):
        arrays.update({prefix+'_LJ':np.ones((n,17)),prefix+'_z':z.copy(),prefix+'_C':np.zeros((n,4)),
            prefix+'_level':np.zeros((n,15)),prefix+'_u':np.ones(n),
            prefix+'_common_ready':np.ones((n,17),bool),prefix+'_joint_ready':np.ones((n,17),bool)})
    fitted=dict(policy='FULL',active=active,parameters={},fitted={r:True for r in ('A','L','S')})
    for r,width in (('A',5),('L',20),('S',21)):
        shared=np.zeros(width)
        if r=='S': shared[-1]=.1
        fitted['parameters'][r]=dict(private=np.zeros((17,3)),shared=shared)
    out=issuing.issue(fitted,arrays);counts,passed=issuing.support(arrays,out)
    assert passed and (counts[active]==n).all() and (counts[9:]==0).all()
    same=dict(fitted,policy='A_ONLY',parameters={'A':fitted['parameters']['A']},fitted={'A':True,'L':False,'S':False})
    a=issuing.issue(same,arrays);assert not issuing.support(arrays,a)[1]
    for r in (1,2,3): np.testing.assert_array_equal(a['forecasts'][0],a['forecasts'][r])
    def poison(): raise AssertionError('cold response decoded')
    cold=fit({'policy':'COLD_LJ','active':np.arange(8)},poison,global_precontrol_passed=True)
    np.testing.assert_array_equal(issuing.issue(cold,arrays)['forecasts'],np.ones((4,n,17)))
    # True h-specific label+denominator selection, never current outer source.
    for h in (1,5,22):
        key=f'full_2015Q1_{h}';dates=np.array(['2015-02-02'],dtype='datetime64[D]')
        v=np.array([['2015-02-03','2015-02-09','2015-03-04']],dtype='datetime64[D]')
        raw=dict(names=np.array(io.NAMES),s=dates,v=np.tile(v[:,io.H.index(h),None],(1,17)),
            L_J=np.full((1,17),float(h)),Y=np.full((1,17),float(h)+1),mask19=np.ones((1,17),bool),
            end=np.datetime64('2015-03-31'),h=np.array(h),tag=np.array('full'),block=np.array('2015Q1'))
        class Data:
            def __enter__(self):return self
            def __exit__(self,*_):return False
            def __getitem__(self,k):return raw[k]
        a=dict(tag=np.array('full'),h=np.array(h),cut=np.datetime64('2015-04-01'),train_s=dates,train_v=v,
            train_i=np.array([4]),train_key=np.array([key]),train_row=np.array([0]),train_LJ=np.array([float(h)]))
        lineage={'records':{key:{'civil_native':{'path':'PURE.npz','sha256':'x'}}}}
        with patch.object(io,'opaque',lambda _: 'x'),patch.object(io.np,'load',lambda *a,**k:Data()):
            r=io.responses(a,np.array([0]),lineage)
            assert set(r)=={'Y','LJ'} and r['Y'][0]==h+1 and r['LJ'][0]==h
            raw['mask19'][0,4]=False
            try:io.responses(a,np.array([0]),lineage)
            except ValueError:pass
            else:raise AssertionError('not-ready teacher accepted')
    encoded=io.serialized(dict(policy='A_ONLY',fitted={'A':True,'L':False,'S':False},parameters={'A':{
        'beta_decimal':np.array(['1E-2']),'certificate':{'gradient_decimal':np.array(['0E+0']),'warmstart':{'authoritative':False}}}}))
    assert json.loads(str(encoded['A_certificate_json']))['gradient_decimal']==['0E+0']
    summaries=[dict(branch=tag,block=f'{y}Q{q}',h=h,passed=q!=1) for tag,year in (('full',2016),('T2019',2018))
        for h in (1,5,22) for y in range(2015,year) for q in (1,2,3,4)]
    summaries += [dict(branch=tag,block=str(year),h=h,passed=True) for tag,year in (('full',2016),('T2019',2018)) for h in (1,5,22)]
    assert len(issuing.gates(summaries))==6 and all(g['passed'] for g in issuing.gates(summaries))
    print('PASS 841 HEAD mature3h join/cold-lazy/partial inactive/policy/same9 support/cert serialization; readers 0')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true',required=True)
    parser.parse_args();check()
