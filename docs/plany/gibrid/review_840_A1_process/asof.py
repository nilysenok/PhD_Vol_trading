"""Independent fake raw histories: cut scale, no quality key drop, prefix queries."""
import numpy as np
from models_v2.gl3v.gibrid import a1_process840 as P,a1_native840 as N


def run():
    ds=np.arange(np.datetime64('2014-01-01'),np.datetime64('2017-01-01'),3)
    dates=[ds.copy() for _ in N.NAMES]
    values=[(1+.2*np.sin(np.arange(len(ds))/3))*(1+i/10) for i in range(17)]
    cut=np.datetime64('2015-01-01');past=[d[d<cut] for d in dates]
    rewards=[v[d<cut] for d,v in zip(dates,values)];model=P.fit(N.NAMES,past,rewards,cut)
    assert model['ready']
    np.testing.assert_allclose(model['ell'],[np.mean(v[-22:]) for v in rewards],atol=1e-14,rtol=0)
    for origin in np.array(['2015-01-01','2015-02-01','2015-05-15'],dtype='datetime64[D]'):
        axis=np.array([origin]);base=P.query(model,dates,values,axis)
        changed=[np.where(d>=origin,99.,v) for d,v in zip(dates,values)]
        physical_dates=[d[d<origin] for d in dates];physical_values=[v[d<origin] for d,v in zip(dates,values)]
        for test in (P.query(model,dates,changed,axis),P.query(model,physical_dates,physical_values,axis)):
            for k in ('mu','reason','last_date','state'):np.testing.assert_array_equal(test[k],base[k])
    changed=[v.copy() for v in rewards];changed[0][50]=0
    zero=P.fit(N.NAMES,past,changed,cut)
    np.testing.assert_array_equal(zero['civil_counts'],model['civil_counts']);np.testing.assert_array_equal(zero['pi'],model['pi'])
    d,q,valid,e,age=P.history(N.NAMES[0],past[0],changed[0])
    assert len(d)==len(past[0]) and q[50]==0 and not valid[50] and age[50]==0
    try:P.fit(N.NAMES,dates,values,cut)
    except ValueError as exc:assert str(exc)=='FIT_FUTURE_OR_CURRENT_KEY'
    else:raise AssertionError('untrimmed fit future accepted')
    return dict(passed=True,cut_frozen_scale=True,future_value_mutation_invariant=True,
        physical_query_prefix_invariant=True,zero_measurement_keeps_canonical_presence=True,
        untrimmed_fit_rejected=True,actual_raw_or_target_reads=0)


if __name__=='__main__':print(run())
