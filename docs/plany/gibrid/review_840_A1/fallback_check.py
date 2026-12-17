"""Independent A1v2 rank/cut fallback fixtures; invented arrays only."""
import json
from pathlib import Path
import sys
import numpy as np
from . import head_reference as ref,fallback_reference as policy
from models_v2.gl3v.gibrid import a1_head840 as primary,a1_bank840 as bank

DOC=Path(__file__).resolve().parent


def main():
    index=np.repeat(np.arange(9),27);origin=np.tile(np.arange(27),9)+index
    c=np.sin(origin*.21+index*.17);h=np.cos(origin*.31-index*.11);s=np.sin(origin*.53+index*.33)
    fixtures=([c,h,s],[c,c*0,c*0],[c,c*0,s],[c,h,2*h])
    expected=([1,1],[0,0],[0,1],[1,0])
    policies=[]
    for columns,ranks in zip(fixtures,expected):
        x=np.column_stack(columns)
        a=[primary.design(index,origin,x,r) for r in ('C','H','S')]
        b=[ref.design(index,origin,x,r) for r in ('C','H','S')]
        actual=primary.rank_gate(*a);own=ref.rank(*b)
        np.testing.assert_array_equal(actual['ranks'],ranks)
        np.testing.assert_array_equal(own['ranks'],ranks)
        chosen=policy.mode(9,own)
        assert primary.policy(9,actual['ranks'])==chosen
        query=dict(train_i=index,train_s=origin,train_x=x,
            query_ready=np.zeros((3,17),bool),query_x=np.full((3,17,3),np.nan))
        detail=bank.potential(query)
        assert str(detail['head_policy'])==chosen and not bool(detail['potential'])
        policies.append(chosen)
    # Ready/cap arithmetic including an inactive name and unknown NaN query.
    anchor=np.linspace(.5,2.,17);names=np.arange(17);ready=np.ones(17,bool);ready[2]=False
    x=np.column_stack((np.linspace(-1,1,17),np.ones(17),np.zeros(17)));x[2]=np.nan
    private=np.r_[np.linspace(-.2,.2,9),np.zeros(8)];shared=np.array([.8,-1.2])
    output,raw=primary.predict_with_policy('C_ONLY',{'C':(private,shared)},anchor,names,x,ready)
    c_output=anchor.copy();c_raw=np.zeros(17)
    for i in np.flatnonzero(ready):
        c_raw[i]=private[i]+shared[0]+shared[1]*x[i,0]
        c_output[i]*=np.exp(min(.5,max(-.5,c_raw[i])))
    issued,eta=policy.issue_c_only(c_output,c_raw)
    np.testing.assert_array_equal(raw,eta)
    np.testing.assert_array_equal(output,issued)
    assert primary.policy(8,[1,1])=='COLD_LJ' and policy.mode(8,{})=='COLD'
    cold,cold_eta=primary.predict_with_policy('COLD_LJ',{},anchor,names,x,ready)
    np.testing.assert_array_equal(cold,np.repeat(anchor[None,:],4,axis=0));assert not cold_eta.any()
    zero=dict(x=np.zeros((3,1)),weights=np.ones(3),take=np.arange(3))
    try:primary.rank_gate(zero,zero,zero)
    except ArithmeticError:pass
    else:raise AssertionError('zero scale accepted')
    for scale in (0.,float('nan'),float('inf')):
        try:policy.mode(9,dict(reference=scale,ranks=[0,0]))
        except ArithmeticError:pass
        else:raise AssertionError('bad reference accepted')
    out=dict(passed=True,scope='A1_V2_PRE_PROCESS_STATIC_FALLBACK',historical_reads=0,
        key_metadata_already_exposed=True,RV_reads=0,process_fit=0,pi_fit=0,head_fit=0,quality=0,
        rank_cases=list(expected),policies=policies,C_ONLY_bitwise=True,no_H_ONLY=True,
        unknown_common_mask=True,query_shortage_not_policy=True,invalid_scale_STOP=True,cold_no_fit=True)
    target=DOC/'fallback_validation.json'
    if '--check' in sys.argv:assert json.loads(target.read_text())==out
    else:
        with target.open('x') as stream:json.dump(out,stream,sort_keys=True,indent=2);stream.write('\n')
    print('PASS independent A1v2 rank/fallback/cap/cold/query-shortage; RV/process/head/quality0')


if __name__=='__main__':main()
