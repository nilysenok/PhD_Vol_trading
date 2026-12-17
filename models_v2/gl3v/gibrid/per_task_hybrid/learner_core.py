"""Original V2 objective/gradient and projected KKT; no fitting or readers."""
import math
import numpy as np
from .learner_stats import Replay


def start(width):
    return np.r_[1.,np.zeros(width-1),0.,np.ones(4)/4]


def simplex(x):
    x=np.asarray(x,float);u=np.sort(x)[::-1];c=np.cumsum(u)-1
    at=np.flatnonzero(u-c/np.arange(1,len(x)+1)>0)[-1]
    return np.maximum(x-c[at]/(at+1),0.)


def project(theta,width):
    return np.r_[np.maximum(theta[:width+1],0.),simplex(theta[width+1:])]


def kkt(theta,gradient,width):
    theta=np.asarray(theta,float)
    feasibility=max(float(max(0.,-theta.min())),abs(float(theta[width+1:].sum())-1))
    residual=float(np.max(abs(theta-project(theta-np.asarray(gradient),width))))
    return dict(projected_gradient_inf=residual,feasibility=feasibility)


def predict(theta,problem,queries,*,enforce_simplex=True):
    if enforce_simplex and abs(float(np.sum(np.asarray(theta)[problem.width+1:]))-1)>1e-10:
        raise ValueError('LEARNER_QUERY_SIMPLEX')
    replay=Replay(problem,theta,ambient=not enforce_simplex)
    return tuple(replay.at(int(day),phi) for day,phi in queries)


def evaluate(theta,problem):
    n=len(problem.teachers);m=problem.width
    if not n:raise ValueError('LEARNER_EMPTY_OWN_HISTORY')
    theta=np.asarray(theta,float)
    predictions=predict(theta,problem,[(r.origin,r.phi) for r in problem.teachers],enforce_simplex=False)
    losses=[];scores=[];means=[]
    for row,(mu,gradient) in zip(problem.teachers,predictions):
        losses.append(row.ratio/mu+math.log(mu));scores.append((1-row.ratio/mu)*gradient/mu);means.append(mu)
    center=start(m);difference=theta-center
    penalty=.5*math.fsum(float(v*v) for v in difference)+math.fsum(theta[1:m])
    prior_gradient=difference.copy();prior_gradient[1:m]+=1
    gradient=(np.array([math.fsum(float(g[j]) for g in scores) for j in range(len(theta))])+prior_gradient)/n
    value=(math.fsum(losses)+penalty)/n
    if not math.isfinite(value) or not np.isfinite(gradient).all():raise ArithmeticError('LEARNER_OBJECTIVE_UNREPRESENTABLE')
    return dict(J=value,gradient=gradient,penalty=penalty,n=n,means=np.array(means),
        original_task_mean=True,source_adapter=False,trial_parameters_integrated=False)
