"""Synthetic R10B exact measure/aggregation checks; no historical inputs."""
from decimal import Decimal,localcontext
from fractions import Fraction
import json
import numpy as np
import pytest
import aggregation as a


def run(y,f,ticker=None,quarter=None,missing=None,z=None):
    n=len(y)
    return a.evaluate(np.asarray(y,float),np.asarray(f,float),np.asarray(ticker if ticker is not None else ['A']*n),
        np.asarray(quarter if quarter is not None else [1]*n),np.asarray(missing if missing is not None else [0]*n),np.asarray(z if z is not None else [0]*n))


def decimal_fraction(v):return Decimal(v.numerator)/Decimal(v.denominator)


def contains(bounds,value):
    with localcontext() as context:
        context.prec=80
        assert decimal_fraction(bounds[0])<=value<=decimal_fraction(bounds[1])


def opposite_cost():
    with localcontext() as context:
        context.prec=80
        return (Decimal(2).ln()-Decimal(1)/2)/2


def test_opposite_actions_equality_and_exact_children():
    b,w=run([1,1],[[1,2],[2,1]],z=[0,1])
    assert tuple(b)==a.NAMES and all(isinstance(v,Fraction) for pair in b.values() for v in pair)
    contains(b['V_bit'],opposite_cost());contains(b['U_bit'],opposite_cost())
    assert b['V_bit']==b['U_bit'] and b['C_Z']==a.ZERO and b['V_missing']==a.ZERO
    assert b['V_bit'][0]>0 and w['bit_comparison']=='overlap'
    assert w['target_status']=='empirical_upper_witness'
    parents=[c for c in w['cells'] if c['partition']=='H'];assert len(parents)==1
    p=parents[0]
    children=[c for c in w['cells'] if c['partition']=='Z']
    for j in range(2):
        exact=sum((Fraction(c['lo'][j],1<<c['power']) for c in children),Fraction(0))
        assert Fraction(p['lo'][j],1<<p['power'])==exact


def test_empty_bit_branch_p_zero_one_and_missing_only_gain():
    for z in ([0,0],[1,1]):
        b,_=run([1,1],[[1,2],[2,1]],z=z)
        assert b['V_bit']==b['U_bit']==a.ZERO
        assert b['C_H']==b['C_M']==b['C_Z']
    b,w=run([1,1],[[1,2],[2,1]],missing=[0,1],z=[0,0])
    contains(b['V_missing'],opposite_cost())
    assert b['C_M']==b['C_Z']==b['V_bit']==b['U_bit']==a.ZERO
    assert b['V_missing'][0]>0 and w['rows']==2


def test_unequal_history_normalizes_actual_tickers_not_pooled_rows():
    b,w=run([1,1,1],[[1,2],[2,1],[1,1]],ticker=['A','A','B'],z=[0,1,0])
    with localcontext() as context:
        context.prec=80
        contains(b['C_H'],opposite_cost()/2)
        assert decimal_fraction(b['C_H'][1])<opposite_cost()*Decimal(2)/3
    assert w['tickers']==2 and w['rows_by_ticker']=={'A':2,'B':1}
    assert w['weights']=={'A':Fraction(1,4),'B':Fraction(1,2)}


def test_quarter_freedom_and_identical_actions_not_deduplicated():
    b,_=run([1,1],[[1,2],[2,1]],quarter=[1,2],z=[0,1])
    assert all(v==a.ZERO for v in b.values())
    b,w=run([1,2,4,8],[[2,2,2],[3,3,3],[5,5,5],[6,6,6]],missing=[0,1,0,1],z=[0,0,1,0])
    assert b['V_missing']==b['V_bit']==b['U_bit']==a.ZERO and b['C_H']==b['C_M']==b['C_Z']
    assert w['actions']==3
    assert all(c['possible_codes']==(0,1,2) and c['upper_code']==c['exact_code']==0 for c in w['cells'])


def test_permutation_and_json_exact_serialization():
    y=np.array([1.,2.,1.,3.,1.,2.]);f=np.array([[1.,2.],[3.,1.],[2.,1.],[2.,3.],[1.,2.],[2.,1.]])
    t=np.array(['B','A','B','A','A','B']);q=np.array([1,1,1,2,2,2]);m=np.array([0,1,0,0,1,0]);z=np.array([0,0,1,1,0,0])
    b,w=a.evaluate(y,f,t,q,m,z)
    order=np.array([5,2,0,4,1,3]);c,v=a.evaluate(y[order],f[order],t[order],q[order],m[order],z[order])
    # Directed float sums may depend on row order, so compare rigorous overlap,
    # not equality of binary64 reduction paths.
    for key in b:assert max(b[key][0],c[key][0])<=min(b[key][1],c[key][1])
    permuted,_=a.evaluate(y,f[:,::-1],t,q,m,z)
    for key in b:assert b[key]==permuted[key]
    encoded=json.loads(json.dumps(a.serialize(b,w)))
    assert encoded['version']==1 and encoded['integer_encoding']=='decimal-string'
    for key,pair in encoded['bounds'].items():
        restored=tuple(Fraction(int(x['numerator']),int(x['denominator'])) for x in pair)
        assert restored==b[key]
    assert isinstance(encoded['witness']['cells'][0]['lo'][0],str)


def test_close_actions_do_not_trigger_unjustified_exact_code():
    f=np.array([[1.1,np.nextafter(1.1,2.)],[1.1,np.nextafter(1.1,2.)]])
    _,w=run([1,1],f)
    for cell in w['cells']:
        assert cell['exact_code'] is None
        assert cell['possible_codes']==(0,1)
    # An upper_code is retained only as a certificate witness, not a proof of identity.
    assert all(c['upper_code'] in (0,1) for c in w['cells'])


def test_single_action_and_input_rejections():
    b,_=run([1,2,3],[[2],[2],[2]],missing=[0,1,0],z=[0,0,1])
    assert b['V_missing']==b['V_bit']==b['U_bit']==a.ZERO
    with pytest.raises(ValueError):run([1],[[1]],missing=[1],z=[1])
    with pytest.raises(ValueError):run([1],[[1]],quarter=[5])
    with pytest.raises(ValueError):run([1],[[1]],quarter=[1.5])
    with pytest.raises(ValueError):run([0],[[1]])
    with pytest.raises(ValueError):run([1],[[np.inf]])
    with pytest.raises(ValueError):run([],np.empty((0,2)))
    with pytest.raises(ValueError):run(np.ones(253),np.ones((253,2)))


def test_all_six_bounds_contain_independent_decimal80_finite_table():
    rng=np.random.default_rng(14);n=22
    y=np.exp(rng.uniform(-1,1,n));f=np.exp(rng.uniform(-1,1,(n,4)))
    ticker=np.array(['A']*7+['B']*15);quarter=rng.integers(1,5,n)
    missing=rng.integers(0,2,n);z=np.where(missing,0,rng.integers(0,2,n))
    bounds,w=a.evaluate(y,f,ticker,quarter,missing,z)
    with localcontext() as context:
        context.prec=80
        losses=[[Decimal.from_float(float(v))/Decimal.from_float(float(g))-1
                 -Decimal.from_float(float(v)).ln()+Decimal.from_float(float(g)).ln() for g in row] for v,row in zip(y,f)]
        def risk(depth):
            keys=[tuple([ticker[k],int(quarter[k]),int(missing[k]),int(z[k])][:depth]) for k in range(n)]
            total=Decimal(0)
            for key in set(keys):
                rows=[k for k in range(n) if keys[k]==key]
                total+=min(sum((losses[k][j] for k in rows),Decimal(0)) for j in range(4))/(2*int(np.count_nonzero(ticker==key[0])))
            return total
        ch,cm,cz=[risk(k) for k in (2,3,4)];ub=Decimal(0)
        for key in set(zip(ticker.tolist(),quarter.tolist(),missing.tolist())):
            groups=[[k for k in range(n) if (ticker[k],quarter[k],missing[k])==key and z[k]==bit] for bit in (0,1)]
            zero,one=groups
            if not zero or not one:continue
            delta=[sum((losses[k][j] for k in one),Decimal(0))/len(one)-sum((losses[k][j] for k in zero),Decimal(0))/len(zero) for j in range(4)]
            ub+=Decimal(len(zero)*len(one))*(max(delta)-min(delta))/(2*int(np.count_nonzero(ticker==key[0]))*(len(zero)+len(one)))
        expected=dict(C_H=ch,C_M=cm,C_Z=cz,V_missing=max(Decimal(0),ch-cm),V_bit=max(Decimal(0),cm-cz),U_bit=ub)
        for key,value in expected.items():contains(bounds[key],value)
    encoded=a.serialize(bounds,w)['witness']
    assert sum(c['n'] for c in w['cells'] if c['partition']=='Z')==n
    for original,stored in zip(w['cells'],encoded['cells']):
        for low,packed in zip(original['lo'],stored['lo']):
            assert Fraction(low,1<<original['power'])==Fraction(int(packed),1<<int(stored['power']))
