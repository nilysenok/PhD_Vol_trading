"""Pure frozen841 diagnostic checks; invented data, zero actual readers."""
from decimal import Decimal,localcontext
import copy
import json
import numpy as np
from . import fixtures,projection,rich_basis,losses,moments,block,episodes


def fail(call):
    try:call()
    except (ValueError,ArithmeticError,AssertionError):return
    raise AssertionError('EXPECTED_STOP')


def projection_checks(a):
    p=projection.fit(a)
    assert p['status']=='AVAILABLE' and p['coefficient'].shape==(47,30)
    assert p['tau']==float(a['tau']) and p['tau_source']=='INPUT_ORIGINAL_AUGMENTED_XS'
    assert p['residual_rank']<=15 and p['nominal_H_columns']==30
    np.testing.assert_array_equal(p['knots'][[0,2,4,6]],a['geometry_knots'])
    xl=np.column_stack((a['XA'],a['Xq']));w=a['geometry_weights']
    normal=np.einsum('ni,n,nj->ij',xl,w,p['training_residual'],optimize=False)
    np.testing.assert_allclose(normal,0.,atol=1e-10,rtol=0.)
    other=copy.deepcopy(a);other['query_source_coordinates'][:]=100.
    q=projection.fit(other)
    np.testing.assert_array_equal(q['coefficient'],p['coefficient'])
    np.testing.assert_array_equal(q['knots'],p['knots'])
    h,defined=projection.query(p,a)
    assert not defined[0,0] and not defined[2].any() and defined[0,16]
    assert np.isnan(h[~defined]).all() and np.isfinite(h[defined]).all()
    tied,_,_,_=fixtures.example(True)
    unavailable=projection.fit(tied)
    assert unavailable['status']=='UNAVAILABLE' and unavailable['reason']=='RICHER_TIED_KNOTS'
    only=dict(a,policy=np.array('A_ONLY'))
    assert projection.fit(only)['issued_L_is_fitted'] is False
    cold=dict(policy=np.array('COLD_LJ'))
    assert projection.fit(cold)['status']=='UNAVAILABLE'
    primary_tied=dict(a,geometry_knots_valid=False)
    assert projection.fit(primary_tied)['reason']=='PRIMARY_TIED_KNOTS'
    k=p['knots'];outside=np.array([k[0]-2.,k[-1]+2.])
    np.testing.assert_array_equal(rich_basis.basis(outside,k,2),np.zeros((2,6)))
    return p,h,defined


def cost_checks():
    for value in (0.,1e-16,-1e-16,1e-6,-1e-6,.009,-.009,.1,-.8):
        with localcontext() as context:
            context.prec=60;b=Decimal.from_float(value);truth=(-b).exp()-1+b
        got=float(losses.remainder(np.array([value]))[0])
        np.testing.assert_allclose(got,float(truth),atol=1e-40,rtol=2e-14)


def run():
    a,head,y,v=fixtures.example();p,h,defined=projection_checks(a);cost_checks()
    result=block.analyze(a,head,y,v)
    assert set(result['contrasts'])=={'SL','SK','LA','ALJ','LLJ','SLJ','KLJ'}
    ok,w=losses.m17(y);local=moments.heldout(h,defined,y,head['forecasts'][1],w,ok,'AVAILABLE')
    at=ok&defined
    expected=np.sum(h[at]*(w[at]*(1-y[at]/head['forecasts'][1][at]))[:,None],axis=0)
    np.testing.assert_allclose(local['moment'],expected,atol=1e-12,rtol=0.)
    assert 0<local['coverage_weight']<1 and local['unavailable_weight']>0
    assert local['renormalized'] is False and result['rich_heldout']['issued_L_is_fitted']
    unavailable=moments.heldout(np.full(y.shape+(30,),np.nan),np.zeros(y.shape,bool),y,
        head['forecasts'][1],w,ok,'UNAVAILABLE')
    assert unavailable['moment'] is None and unavailable['coverage_weight']==0
    fail(lambda:moments.heldout(h,defined,y,head['forecasts'][1],w,ok,'UNAVAILABLE'))
    fail(lambda:block.analyze(a,head,y,np.broadcast_to(a['s'][:,None],y.shape)))
    for label,row in result['contrasts'].items():
        ordinary=row['cells']['ordinary_delta'].sum()
        for rows in row['profiles'].values():
            np.testing.assert_allclose(sum(r['profile']+r['scale'] for r in rows),ordinary,atol=1e-11,rtol=0.)
        literal=row['upward_correction_when_Y_le_control']
        assert literal['ordinary_harm']>=-1e-14
    merged=episodes.combine({'toy':result})
    assert merged['H_vectors_pooled'] is False and merged['independence_claimed'] is False
    for row in merged['source_update_episodes']:assert row['unique_source_update_count']==1
    assert len(result['source']['identities'])<result['source']['known_origins']
    events=losses.episode_registry([dict(branch='full',name='N0',target_date='2016-01-09',
        origin='2016-01-05',h=horizon,gain=.1) for horizon in (1,5,22)])
    assert len(events)==1 and events[0]['horizons']==[1,5,22]
    return dict(passed=True,actual_source_reads=0,actual_HEAD_reads=0,actual_input_reads=0,
        actual_Y_reads=0,actual_loss_reads=0,extra_fits=0,new_forecasts=0,admission_gate_changed=False,
        rich_columns=30,rich_added_rank=p['residual_rank'],H_coverage=local['coverage_weight'])


if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
