"""Same fixed theta/pi, new conditional-LATE measurement policy; no source IO."""
import math
import numpy as np
from ..dynamic_joint_a.arrival import advance,weekday,HORIZONS,IntegrationStop
from ..dynamic_joint_a.tail import posterior,log_point_mean,log_mean_sup
from ..dynamic_joint_a.filter import begin,receive,posterior as filtered_posterior

SOURCE_ADAPTER=False


def integrate_current(parameters,mean,covariance,origin,pi,*,absolute_tolerance,relative_tolerance,max_days):
    """Posterior is dated origin. Count future keys from origin+1, never today."""
    weekday(origin);mean,covariance=posterior(parameters,mean,covariance)
    if type(max_days) is not int or max_days<1:raise ValueError('LATE_RESOURCE_CAP')
    if not all(math.isfinite(x) and x>0 for x in (absolute_tolerance,relative_tolerance)):raise ValueError('LATE_TAIL_TOLERANCES')
    n=len(parameters.alpha);pi=np.asarray(pi,float)
    if pi.shape!=(n,7) or not np.isfinite(pi).all() or ((pi<0)|(pi>1)).any() or (pi.sum(1)<=0).any():raise ValueError('LATE_PI')
    upper=log_mean_sup(parameters,mean,covariance)
    counts=np.full((n,max(HORIZONS)),-np.inf);counts[:,0]=0.
    partial=np.full((n,len(HORIZONS)),-np.inf)
    for used in range(1,max_days+1):
        day=origin+used
        counts,mass,tail=advance(counts,pi[:,weekday(day)])
        log_m=log_point_mean(parameters,mean,covariance,used)
        partial=np.logaddexp(partial,mass+log_m[:,None])
        error=upper[:,None]+tail;finite=np.isfinite(partial);relative=np.full(partial.shape,np.inf)
        np.subtract(error,partial,out=relative,where=finite)
        certified=finite&(error<=math.log(absolute_tolerance))&(relative<=math.log(relative_tolerance))
        if certified.all():
            try:forecast=np.array([[math.exp(float(v)) for v in row] for row in partial])
            except OverflowError as exc:raise IntegrationStop('LATE_FORECAST_OVERFLOW') from exc
            if not np.isfinite(forecast).all() or (forecast<=0).any():raise IntegrationStop('LATE_FORECAST_UNREPRESENTABLE')
            return dict(forecasts=forecast,log_partial=partial,log_tail_probability=tail,
                log_error_bound=error,log_relative_error_bound=relative,days_used=used,
                state_day=origin,origin=origin,last_integrated_day=day,horizons=HORIZONS,
                renormalized=False,source_adapter=False,parameter_posterior_integrated=False)
    raise IntegrationStop('LATE_RESOURCE_CAP_NO_CERTIFIED_FORECAST')


def issue(parameters,past_mean,past_covariance,last_day,origin,current_marks,pi,tail):
    """One full supplied batch of current-date marks; no origin or target shift.

    Marks use frozen filter (name_index,status,value), only for the SAME origin.
    Empty marks mean no current measurements, not known absence of today's key.
    Caller must supply the conditional-LATE availability proof before actual use.
    """
    weekday(last_day);weekday(origin)
    if last_day>=origin:raise ValueError('LATE_REQUIRES_STRICT_PAST_INPUT')
    state=receive(parameters,begin(parameters,last_day,past_mean,past_covariance),origin,tuple(current_marks))
    mean,covariance=filtered_posterior(parameters,state)
    result=integrate_current(parameters,mean,covariance,origin,pi,**tail)
    return dict(result,state_mean=mean,state_covariance=covariance,
        information_policy='RAW_DATE_LE_ORIGIN_CONDITIONAL_LATE',
        comparison_policy='SAME_ORIGIN_NO_TARGET_SHIFT',current_marks=len(state.marks),
        fit_run=False,pi_refitted=False)


def current_batch(dated_rows,origin):
    """Supplied (date,index,status,value) rows; future values are never inspected."""
    weekday(origin);batch=[]
    for row in dated_rows:
        day=row[0];weekday(day)
        if day==origin:batch.append(tuple(row[1:]))
    return tuple(batch)
