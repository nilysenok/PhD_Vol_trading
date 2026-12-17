"""Synthetic-only first-personal-key integration: no source, fitting or renorm."""
import math
import numpy as np
from .tail import posterior,log_point_mean,log_mean_sup

HORIZONS=(1,5,22)
SOURCE_ADAPTER=False


class IntegrationStop(ArithmeticError):
    """No forecast is returned when representation or resource bounds fail."""


def weekday(day):
    if type(day) is not int:raise ValueError('A_ARRIVAL_INTEGER_CIVIL_DAY')
    return (day+3)%7  # Unix epoch day0 is Thursday; Monday=0.


def advance(log_counts,probability):
    """Unnormalised exact-count masses0..21; >=22 is absorbing, not recycled."""
    pi=np.asarray(probability,float);lp=np.full(pi.shape,-np.inf);lq=lp.copy()
    np.log(pi,out=lp,where=pi>0);np.log1p(-pi,out=lq,where=pi<1)
    arrival=log_counts[:,np.array(HORIZONS)-1]+lp[:,None]
    updated=log_counts+lq[:,None]
    updated[:,1:]=np.logaddexp(updated[:,1:],log_counts[:,:-1]+lp[:,None])
    tails=np.column_stack([np.logaddexp.reduce(updated[:,:h],axis=1) for h in HORIZONS])
    return updated,arrival,tails


def integrate(parameters,mean,covariance,last_day,origin,pi,
              absolute_tolerance,relative_tolerance,max_days):
    """T_h is the h-th key STRICTLY after origin; one future M vector/day."""
    weekday(last_day);weekday(origin)
    if last_day>=origin:raise ValueError('A_ARRIVAL_CURRENT_STATE_NOT_PAST')
    if type(max_days) is not int or max_days<1:raise ValueError('A_ARRIVAL_RESOURCE_CAP')
    if not all(math.isfinite(x) and x>0 for x in (absolute_tolerance,relative_tolerance)):
        raise ValueError('A_ARRIVAL_POSITIVE_NUMERICAL_TOLERANCES')
    mean,covariance=posterior(parameters,mean,covariance)
    names=len(parameters.alpha);pi=np.asarray(pi,float)
    if pi.shape!=(names,7) or not np.isfinite(pi).all() or ((pi<0)|(pi>1)).any():
        raise ValueError('A_ARRIVAL_WEEKDAY_PROBABILITIES')
    if (pi.sum(axis=1)<=0).any():raise ValueError('A_ARRIVAL_TARGET_NOT_ALMOST_SURE')
    upper=log_mean_sup(parameters,mean,covariance)
    log_counts=np.full((names,max(HORIZONS)),-np.inf);log_counts[:,0]=0.
    partial=np.full((names,len(HORIZONS)),-np.inf)
    for used in range(1,max_days+1):
        day=origin+used
        log_counts,mass,tail=advance(log_counts,pi[:,weekday(day)])
        log_m=log_point_mean(parameters,mean,covariance,day-last_day)
        partial=np.logaddexp(partial,mass+log_m[:,None])
        error=upper[:,None]+tail
        finite=np.isfinite(partial)
        relative=np.full(partial.shape,np.inf)
        np.subtract(error,partial,out=relative,where=finite)
        certified=finite&(error<=math.log(absolute_tolerance))&(relative<=math.log(relative_tolerance))
        if certified.all():
            try:forecast=np.array([[math.exp(float(v)) for v in row] for row in partial])
            except OverflowError as exc:raise IntegrationStop('A_ARRIVAL_FORECAST_OVERFLOW') from exc
            if not np.isfinite(forecast).all() or (forecast<=0).any():
                raise IntegrationStop('A_ARRIVAL_FORECAST_UNREPRESENTABLE')
            probability=np.array([[math.exp(float(v)) for v in row] for row in tail])
            return dict(forecasts=forecast,log_partial=partial,log_tail_probability=tail,
                tail_probability=probability,log_error_bound=error,log_relative_error_bound=relative,
                log_mean_sup=upper,days_used=used,last_integrated_day=day,
                mean_vectors_evaluated=used,last_day=last_day,origin=origin,horizons=HORIZONS,
                source_adapter=False,parameter_posterior_integrated=False,renormalized=False)
    raise IntegrationStop('A_ARRIVAL_RESOURCE_CAP_NO_CERTIFIED_FORECAST')
