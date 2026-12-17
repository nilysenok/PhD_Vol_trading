"""Pure artificial checks; forbids filesystem source data and report imports."""
from pathlib import Path
from unittest.mock import patch
import json
import sys
import numpy as np
from .deep_check_metadata import self_test
from .deep_check_parameters import self_test as parameters_test
from .deep_check_fixture import run as table_test
from .deep_check_math import weights,contrast,profile_contrast,grouped_profile,concentration,categories,borrowed,identity


def run():
    rng=np.random.default_rng(83913);y=rng.lognormal(0,.3,(8,17));F=rng.lognormal(0,.2,y.shape)
    y[0,0]=np.nan;y[1,2]=0.;y[2:5,3]=np.nan
    ok,w=weights(y);S=F*np.exp(rng.uniform(-.5,.5,y.shape))
    c,cells=contrast(y,F,S,w,ok)
    p=grouped_profile(y,F,S,w,ok,np.arange(len(y))[:,None])
    np.testing.assert_allclose(p['profile']+p['scale'],c['ordinary_delta'],atol=2.e-12)
    # Absolute literal profile differences recover ordinary contrast on unequal masks.
    piece=profile_contrast(y,F,S,w,ok)
    np.testing.assert_allclose(piece['ordinary'],c['ordinary_delta'],atol=2.e-12)
    tgroups=np.broadcast_to(np.array(['a','b','a','c','c','a','b','d'])[:,None],y.shape).copy()
    tgroups[:,4]='x'
    target=grouped_profile(y,F,S,w,ok,tgroups)
    np.testing.assert_allclose(target['ordinary'],p['ordinary'],atol=2.e-12)
    # Borrowed groups retain original M17 denominators, never re-normalize subset.
    active=np.arange(17)<9;eligible=np.ones(y.shape,bool);eligible[0,0]=False
    masks=categories(active,eligible,eligible&~active[None,:],~eligible)
    parts=borrowed(cells,ok,masks)
    np.testing.assert_allclose(sum(r['gain'] for r in parts.values()),cells.sum(),atol=1.e-14)
    assert parts['common_only']['gain']==float(cells[:,9:].sum())
    assert not np.isclose(w[:,3].sum(),w[:,4].sum())
    ranked=concentration(cells)
    brute=list(sorted(cells.sum(1),reverse=True))
    np.testing.assert_allclose(ranked['without_best_five'],sum(brute[5:]),atol=1.e-14)
    # Sum-zero log shifts do not force QLIKE scale change to zero.
    yy=np.ones((1,17));ff=yy.copy();gg=ff.copy();gg[0,:2]=np.exp([.4,-.4])
    vv,ww=weights(yy);a=profile_contrast(yy,ff,gg,ww,vv)
    assert a['scale']>0 and a['profile']>0
    # Nonlinear cap difference is NOT cap of raw difference.
    assert np.clip(.8,-.5,.5)-np.clip(.6,-.5,.5)==0.
    assert np.clip(.8-.6,-.5,.5)>0
    q=rng.normal(size=(8,2));q0=np.array([.3,-.2]);delta=rng.normal(size=(17,2));delta[~active]=0
    rawK=rng.normal(size=y.shape);rawS=rawK.copy()
    for t,i in zip(*np.where(eligible&active[None,:])):rawS[t,i]+=np.dot(delta[i],q[t]-q0)/2
    rawS[~eligible]=np.nan;rawK[~eligible]=np.nan
    bS=np.clip(rawS,-.5,.5);bK=np.clip(rawK,-.5,.5)
    s=F.copy();k=F.copy();s[eligible]*=np.exp(bS[eligible]);k[eligible]*=np.exp(bK[eligible])
    identity(q,q0,delta,eligible,active,rawS,rawK,bS,bK,F,s,k)
    # Missing private query never gets evaluated as 0*NaN.
    q[0]=np.nan;eligible[0]=False;rawS[0]=np.nan;rawK[0]=np.nan;bS[0]=np.nan;bK[0]=np.nan;s[0]=F[0];k[0]=F[0]
    identity(q,q0,delta,eligible,active,rawS,rawK,bS,bK,F,s,k)
    from .deep_check import authorize
    with patch.object(Path,'read_text',return_value='{"scope":"DEV2016_2018_FIXED839_DEEP_ONLY","read_allowed":false}'):
        try:authorize()
        except AssertionError:pass
        else:raise AssertionError('historical payload gate did not stop')
    assert not any(name in sys.modules for name in ('models_v2.gl3v.gibrid.report839','models_v2.gl3v.gibrid.analysis839','models_v2.gl3v.gibrid.screen591'))
    return dict(historical_gate_denied=True,primary_math_imported=False,table_schema=table_test(),parameters=parameters_test(),metadata=self_test(),passed=True,currentY=False,quality_read=False,forecast_payload_read=False,
        independent_literal_profile_scale=True,unequal_masks_M17=True,borrowed_no_renormalization=True,
        concentration_1_5=True,cap_difference_not_clip_difference=True,private_identity=True,
        sumzero_not_zero_scale=True,grouped_target_identity=True)


if __name__=='__main__':
    # Reader denial covers accidental NPZ/current payload access during pure validation.
    with patch('numpy.load',side_effect=AssertionError('historical payload forbidden')):
        result=run()
    p=Path(__file__).with_name('deep_check_synthetic.json')
    p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent pure839 deep math; no currentY/quality/source payload')
