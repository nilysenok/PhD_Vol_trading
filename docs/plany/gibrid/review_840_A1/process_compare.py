"""Independent numerical comparisons/provenance on caller-supplied payloads."""
from hashlib import sha256
import json
import numpy as np


def same(left,right,strict=False):
    left,right=np.asarray(left),np.asarray(right)
    assert left.shape==right.shape
    if left.dtype.kind in 'fc' or right.dtype.kind in 'fc':
        np.testing.assert_array_equal(np.isfinite(left),np.isfinite(right))
        finite=np.isfinite(left)
        if finite.any():
            error=abs(left[finite]-right[finite]);scale=np.maximum(abs(right[finite]),1e-300)
            assert error.max()<=1e-11,(error.max(),np.max(error/scale))
            if strict:assert np.max(error/scale)<=1e-11,(error.max(),np.max(error/scale))
        np.testing.assert_array_equal(np.isnan(left),np.isnan(right))
    elif left.dtype.kind=='M' or right.dtype.kind=='M':
        np.testing.assert_array_equal(np.isnat(left),np.isnat(right))
        good=~np.isnat(left);np.testing.assert_array_equal(left[good],right[good])
    else:np.testing.assert_array_equal(left,right)


def process(arrays,model,names,cut):
    expected=dict(cut=np.array(cut),names=np.array(names))
    for key in ('counts','active','ell','state_cold','ready','pi','civil_counts','pair_i',
                'pair_next_date','pair_e','pair_age','pair_en','pair_reward','pair_weight','pair_D','filtered_counts'):
        if key in model:expected[key]=model[key]
    if model['ready']:
        expected.update({'kernel_'+key:value for key,value in model['kernel'].items()})
    else:expected['cold_reason']=model['cold_reason']
    stored={key.removeprefix('process_'):value for key,value in arrays.items() if key.startswith('process_')}
    assert set(stored)==set(expected),(set(stored)-set(expected),set(expected)-set(stored))
    for key,value in expected.items():same(stored[key],value)
    return stored


def features(mu,anchor,ready):
    x=np.full((*anchor.shape,3),np.nan)
    for t,i in zip(*np.nonzero(ready)):
        c,h,s=mu[t,i];base=anchor[t,i]
        assert min(c,h,s,base)>0 and np.isfinite([c,h,s,base]).all()
        x[t,i]=np.tanh([np.log(c/base),np.log(h/c),np.log(s/h)])
    return x


def versions(arrays):
    mu,lj=arrays['query_mu'],arrays['query_LJ']
    result=np.empty(lj.shape,dtype='U64')
    for t,origin in enumerate(arrays['s']):
        for i in range(17):
            payload=dict(cut=str(arrays['cut']),parameters=str(arrays['parameter_sha']),
                origin=str(origin),h=int(arrays['h']),i=i,
                mu=[float(x).hex() if np.isfinite(x) else 'UNKNOWN' for x in mu[t,i]],
                LJ=float(lj[t,i]).hex(),state=arrays['query_state'][t,i].tolist(),
                last_date=str(arrays['query_last_date'][t,i]),ready=bool(arrays['query_ready'][t,i]))
            result[t,i]=sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    same(result,arrays['query_quote_sha'])


def targets(dates,origins,h):
    """Strictly-after personal-key ordinal; dates only, never RV labels."""
    out=np.full((len(origins),17),np.datetime64('NaT','D'))
    for i,axis in enumerate(dates):
        index=np.searchsorted(axis,origins,side='right')+h-1
        valid=index<len(axis)
        out[valid,i]=axis[index[valid]]
    return out
