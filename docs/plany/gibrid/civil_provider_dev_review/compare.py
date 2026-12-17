"""Independent array/state/teacher comparison; no source/model readers."""
import numpy as np
import pandas as pd
from hashlib import sha256
from raw_check import target_values

def close(a,b,tol=1e-11):
    if np.asarray(a).dtype.kind in 'fc':np.testing.assert_allclose(a,b,atol=tol,rtol=tol,equal_nan=True)
    else:np.testing.assert_array_equal(a,b)

def forecast(a,b):
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all() and (a>0).all() and (b>0).all()
    absolute=float(np.max(abs(a-b),initial=0));relative=float(np.max(abs(a-b)/abs(b),initial=0))
    assert absolute<=1e-11 and relative<=1e-11
    return absolute,relative

def teachers(frame,a,b,cache,tag,h):
    count=0
    for label,heads in [('bank16',('XP','O','T0','R')),('bank19',('T0',))]:
        for field in ('s','v','i','z','rho','denominator','sourceblock'):close(a[label+'_'+field],b[label+'_'+field])
        s,v,ids=(a[label+'_'+k] for k in ('s','v','i'));assert ((s<v)&(v<a['cut'])).all()
        assert len(set(zip(s.astype(str),ids.tolist())))==len(ids)
        y=target_values(frame,a['names'],s,v,ids,h);den=[]
        for ss,vv,i in zip(s,v,ids):
            block=str(pd.Period(pd.Timestamp(ss),freq='Q'));c=cache[tag,block,h];j=int(c['s'].searchsorted(ss));assert c['s'][j]==ss
            assert vv<=np.datetime64(pd.Period(block).end_time,'D')
            den.append([c[head][j,i] for head in heads])
            close(a[label+'_z'][len(den)-1],c['z16' if label=='bank16' else 'z19'][j,i],0)
        values=np.asarray(den,float).reshape(-1,len(heads));close(values,a[label+'_denominator'],0)
        assert sha256(np.ascontiguousarray(values,dtype='<f8').tobytes()).hexdigest()==str(a[label+'_denominator_sha256'])
        expected=y[:,None]/values if len(heads)>1 else y/values[:,0]
        close(expected,a[label+'_rho'],1e-14)
        assert np.isfinite(expected).all() and (expected>0).all()
        count+=len(ids)
    ids=a['bank19_i'];n=np.bincount(ids,minlength=17)
    np.testing.assert_array_equal(a['bank19_weight'],1/(17*n[ids]) if len(ids) else np.empty(0))
    return count

def state(frame,a,b):
    close(a['state_parameters'],b['state_parameters'])
    for i,name in enumerate(a['names']):
        p=frame[(frame.ticker==name)&(frame.date<=pd.Timestamp(a['end'].item()))].sort_values('date')
        d=p.date.to_numpy('datetime64[D]');r=p.rv.to_numpy().copy()
        if name=='IRAO':r[d==np.datetime64('2015-01-20')]=np.nan
        prior=r[:d.searchsorted(a['cut'])];start=np.flatnonzero(prior>0)[:22][-1]+1
        np.testing.assert_array_equal(b[f'state_dates_{i}'],d[start:])
        expected=b[f'state_path_{i}'][:,d[start:].searchsorted(a['s'])].T
        close(a['state_at_query'][:,:,i],expected)
