"""Production-facing K1/C1-C2, including FIRSTrev1 source reduction domain."""
import copy
import numpy as np
import pandas as pd
import pytest
from .fixtures_runtime49 import make_market


def test_last_actual_h1_short_group_and_missing_row(api):
    d1=np.repeat(np.datetime64('2020-01-02'),6);d4=d1[:2]
    np.testing.assert_array_equal(api['S'].constituents49(d1,d4),[3,5])
    np.testing.assert_array_equal(api['S'].constituents49(d1[:-1],d4),[3,4])
    with pytest.raises(ValueError):api['S'].constituents49(d1,d4[:1])
    with pytest.raises(ValueError):api['S'].constituents49(d1,d4+np.timedelta64(1,'D'))


def test_original_phase_passed_through_safe_zero_and_m1(api):
    day=np.repeat(np.datetime64('2020-01-02'),6)
    raw=np.array([0,0,1,1,1,1],bool);phase=np.array([0,0,1,1,1,1],np.int64)
    safe=np.array([0,0,1,1,0,0],bool)
    q=api['S'].project_teacher49(day,day[:2],raw,phase,safe)
    for key,want in {'j':[3,5],'raw':[True,True],'phase':[1,1],'safe':[True,False],'mult':[1.,1.]}.items():
        np.testing.assert_array_equal(q[key],want)
    assert np.asarray(q['raw']).dtype.kind=='b' and np.asarray(q['phase']).dtype==np.dtype('int64')


@pytest.mark.parametrize('bad',[np.array([0,1,1,0,1,1]),np.array([0.,1.,1.,0.,1.,1.]),np.array([False]*5)])
def test_project_rejects_nonbool_or_shape(api,bad):
    day=np.repeat(np.datetime64('2020-01-02'),6)
    with pytest.raises(ValueError):api['S'].project_teacher49(day,day[:2],bad,np.zeros(6,np.int64),np.zeros(6,bool))


def test_real_h1_unit_phase_before_projection_not_h4_or_seat(api,monkeypatch):
    mk=make_market(api,pd.to_datetime(['2015-01-19','2015-01-20','2015-01-21']))
    S,U=api['S'],api['U'];raw=np.zeros(18,bool);raw[4:11]=True;raw[12:]=True
    original=S.S22.states22;calls=[];phase_real=U.phase_units44
    def states(market,pt,cache=None):
        if pt.tf=='H1':return {t:(raw.copy(),np.ones(len(raw))) for t in market.bars['H1']}
        return original(market,pt,cache)
    def phase(base,day,ticker):
        calls.append((ticker,np.asarray(base).copy(),np.asarray(day).copy()))
        return phase_real(base,day,ticker)
    monkeypatch.setattr(S.S22,'states22',states);monkeypatch.setattr(U,'phase_units44',phase)
    out=S.teacher49(mk,'IRAO',{})
    ids=np.zeros(18,np.int64);counter=0;last=False
    for i,on in enumerate(raw):
        if on and not last:counter+=1
        if on:ids[i]=counter
        last=on
    safe=raw&phase_real(raw,mk.bars['H1']['IRAO'].day,'IRAO')
    j=np.array([3,5,9,11,15,17])
    np.testing.assert_array_equal(out['h1_raw'],raw);np.testing.assert_array_equal(out['h1_phase'],ids)
    np.testing.assert_array_equal(out['h1_safe'],safe)
    np.testing.assert_array_equal(out['safe'],safe[j]);np.testing.assert_array_equal(out['phase'],ids[j])
    assert any(t=='IRAO' and len(d)==18 and np.array_equal(r,raw) for t,r,d in calls)
    np.testing.assert_array_equal(out['mult'],np.ones(6))


@pytest.mark.parametrize('unused',[np.nan,0.,-10.])
def test_unused_h1_open_has_no_new_quote_quality_ban(api,unused):
    mk=make_market(api,n=260);t='AFLT'
    expected=api['S'].teacher49(mk,t,{})
    changed=copy.deepcopy(mk);changed.bars['H1'][t].o[2]=unused
    actual=api['S'].teacher49(changed,t,{})
    for key in ('j','raw','phase','safe','mult'):np.testing.assert_array_equal(actual[key],expected[key])


def test_actual_used_aggregate_mismatch_is_integrity_error(api):
    mk=make_market(api,n=260);mk.bars['H4']['AFLT'].c[4]*=1.01
    with pytest.raises(ValueError):api['S'].teacher49(mk,'AFLT',{})


def test_teacher_future_corruption_keeps_prefix_and_own_membership(api):
    mk=make_market(api,n=270);future=copy.deepcopy(mk);cut=250
    for tf in ('D','H1','H4'):
        for b in future.bars[tf].values():
            mask=b.day>mk.cal['D'][cut]
            for k in ('o','h','l','c'):getattr(b,k)[mask]*=1.37
    a=api['S'].teacher49(mk,'AFLT',{});b=api['S'].teacher49(future,'AFLT',{})
    mask=mk.bars['H4']['AFLT'].day<=mk.cal['D'][cut]
    for key in ('j','raw','phase','safe','mult'):np.testing.assert_array_equal(a[key][mask],b[key][mask])


def test_exact_old_pandas_volume_reduction_not_numpy_sum(api):
    """Independent actual-source counterexample parent447d85, not a new quality rule."""
    mk=make_market(api,n=260);t='AFLT';h1=mk.bars['H1'][t];h4=mk.bars['H4'][t]
    h1.v[:4]=[1e16,1.,1.,1.]
    source=pd.DataFrame({'ticker':[t]*4,'datetime':pd.date_range('2017-01-03 09:00',periods=4,freq='h'),
        'open':h1.o[:4],'high':h1.h[:4],'low':h1.l[:4],'close':h1.c[:4],'volume':h1.v[:4]})
    expected=api['D'].to_h4(source).volume.iloc[0]
    assert expected==10000000000000004. and np.sum(h1.v[:4])==10000000000000000.
    h4.v[0]=expected
    actual=api['S'].teacher49(mk,t,{})
    np.testing.assert_array_equal(actual['j'][:2],[3,5])
    changed=copy.deepcopy(mk);changed.bars['H4'][t].v[0]=np.sum(h1.v[:4])
    with pytest.raises(ValueError):api['S'].teacher49(changed,t,{})
