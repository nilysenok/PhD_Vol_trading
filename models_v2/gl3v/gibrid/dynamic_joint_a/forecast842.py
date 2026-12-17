"""Supplied-array civil/native DYN842 delivery; no fitting or source reader."""
import numpy as np
from .arrival import integrate,HORIZONS,IntegrationStop
from .adapter842.state import issue
from .adapter842.keys import NAMES,day

RULES=('DYN842_D','DYN842_J')


def block(model,source,natives,tail,cold_provider=None):
    first=natives[1]
    for h in HORIZONS:
        n=natives[h]
        if n.cut!=first.cut or n.end!=first.end or n.tag!=first.tag or n.block!=first.block or n.names!=NAMES:
            raise ValueError('842_FORECAST_BLOCK_METADATA')
    civil=np.arange(first.cut,first.end+np.timedelta64(1,'D'));state=issue(model,source,civil,first.end)
    shape=(2,len(civil),17,3);forecasts=np.empty(shape)
    absolute=np.full(shape,np.nan);relative=absolute.copy();days=np.zeros((2,len(civil)),int)
    fitted=model.status=='READY'
    if not fitted:
        if cold_provider is None:raise ValueError('842_COLD_LJ_DELIVERY_REQUIRED')
        forecasts=np.asarray(cold_provider(first.tag,civil,natives),float)
        if forecasts.shape!=shape or not np.isfinite(forecasts).all() or (forecasts<=0).any():
            raise ValueError('842_COLD_CIVIL_LJ_SCHEMA')
    else:
        same=np.array_equal(model.parameters[0].theta,model.parameters[1].theta)
        for t,s in enumerate(civil):
            origin=day(s)
            for family,p in enumerate(model.parameters):
                if family==1 and same:
                    np.testing.assert_array_equal(state['mean'][t,0],state['mean'][t,1])
                    np.testing.assert_array_equal(state['covariance'][t,0],state['covariance'][t,1])
                    forecasts[1,t]=forecasts[0,t];absolute[1,t]=absolute[0,t];relative[1,t]=relative[0,t];days[1,t]=days[0,t]
                    continue
                try:
                    result=integrate(p,state['mean'][t,family],state['covariance'][t,family],origin-1,origin,
                        model.prefix.pi,tail['absolute_tolerance'],tail['relative_tolerance'],tail['max_days'])
                except (ArithmeticError,ValueError) as error:
                    raise IntegrationStop(f'842 {first.tag}/{first.block} {s} {RULES[family]}: {error}') from error
                forecasts[family,t]=result['forecasts'];absolute[family,t]=result['log_error_bound']
                relative[family,t]=result['log_relative_error_bound'];days[family,t]=result['days_used']
    common=dict(names=np.array(NAMES),rules=np.array(RULES),cut=np.array(first.cut),end=np.array(first.end),
        tag=np.array(first.tag),block=np.array(first.block),prefix_key=np.array(model.prefix.cache_key),
        fitted=np.array(fitted),independent_ACTUALTRAIN=np.array('PENDING'),quality=np.array(False),final_admission=np.array(False),
        source_clock=np.array('STATE9_RAW_DATE_LT_ORIGIN'),comparison_clock=np.array('HELD9_CONDITIONAL_LATE'))
    all_civil=dict(common,s=civil,forecasts=forecasts,log_absolute_tail_bound=absolute,
        log_relative_tail_bound=relative,tail_days=days,tail_applicable=np.array(fitted))
    if fitted:all_civil.update(state_mean=state['mean'],state_covariance=state['covariance'])
    native={}
    for hi,h in enumerate(HORIZONS):
        n=natives[h];at=civil.searchsorted(n.s)
        if (at>=len(civil)).any() or not np.array_equal(civil[at],n.s):raise ValueError('842_NATIVE_PROJECTION')
        native[n.key]=dict(common,s=n.s,h=np.array(h),forecasts=forecasts[:,:,:,hi][:,at,:],
            log_absolute_tail_bound=absolute[:,:,:,hi][:,at,:],log_relative_tail_bound=relative[:,:,:,hi][:,at,:],
            tail_days=days[:,at],tail_applicable=np.array(fitted))
    return all_civil,native


def fake_test():
    import pandas as pd
    from .adapter842.synthetic import fake,Packet
    from .adapter842.frame import SourceFrame
    from .adapter842.keys import native
    from .adapter842.prefix import build
    from .adapter842.state import bind
    from .parameters import dimension
    frame=fake();source=SourceFrame(frame[frame.date<=pd.Timestamp('2016-12-31')],'2016-12-31')
    prefix=build(source,np.datetime64('2015-01-01'),'c'*64,'d'*64);theta=np.zeros(dimension(17))
    model=bind(prefix,theta,theta,fit_passed=True);metadata={}
    for h in HORIZONS:metadata[h]=native(Packet(np.arange(np.datetime64('2015-01-01'),np.datetime64('2015-01-05'))),f'full_2015Q1_{h}')
    # Limit fake civil output only; original actual schedule remains unchanged.
    from dataclasses import replace
    metadata={h:replace(n,end=np.datetime64('2015-01-05')) for h,n in metadata.items()}
    civil,projected=block(model,source,metadata,dict(absolute_tolerance=1e-13,relative_tolerance=1e-13,max_days=10000))
    assert civil['forecasts'].shape==(2,5,17,3) and len(projected)==3
    np.testing.assert_array_equal(civil['forecasts'][0],civil['forecasts'][1])
    assert (civil['log_relative_tail_bound']<=np.log(1e-13)).all()
    for h,n in metadata.items():np.testing.assert_array_equal(projected[n.key]['forecasts'],civil['forecasts'][:,:4,:,HORIZONS.index(h)])
    other=theta.copy();other[17:34]=np.linspace(.1,.3,17)
    distinct=bind(prefix,theta,other,fit_passed=True)
    one={h:replace(n,s=n.s[:1],end=np.datetime64('2015-01-01')) for h,n in metadata.items()}
    extra,_=block(distinct,source,one,dict(absolute_tolerance=1e-13,relative_tolerance=1e-13,max_days=10000))
    assert (extra['forecasts'][1]>extra['forecasts'][0]).all()
    missing=SourceFrame(frame[(frame.date<=pd.Timestamp('2016-12-31'))&(frame.ticker!=NAMES[-1])],'2016-12-31')
    cold=bind(build(missing,np.datetime64('2015-01-01'),'c'*64,'d'*64));calls=[]
    fallback=lambda tag,axis,meta:(calls.append(1) or np.full((2,len(axis),17,3),2.))
    cold_out,_=block(cold,missing,metadata,dict(absolute_tolerance=1e-13,relative_tolerance=1e-13,max_days=10000),fallback)
    assert len(calls)==1 and not cold_out['fitted'] and (cold_out['forecasts']==2).all()
    print('PASS fake forecast: all civil, native projection, same-J/D, certified tails; actual reads/fits0')


if __name__=='__main__':fake_test()
