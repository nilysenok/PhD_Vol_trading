"""One canonical constrained fit/task; explicit numerical options, no HP grid."""
import numpy as np
from scipy.optimize import minimize
from .ledger import TASKS
from .learner_core import evaluate,start,kkt


def fit(problem,*,maxiter,gtol,ftol):
    if type(maxiter) is not int or maxiter<1 or not all(np.isfinite(v) and v>0 for v in (gtol,ftol)):
        raise ValueError('LEARNER_EXPLICIT_SOLVER_OPTIONS')
    if not problem.teachers:return dict(status='COLD_NO_OWN_HISTORY',fitted=False,passed=False,theta=None)
    if not problem.inner_bank_queries:
        return dict(status='COLD_NO_QUALIFIED_INNER_ROWS',fitted=False,passed=False,theta=None)
    m=problem.width;initial=start(m);calls=0;last=initial.copy()
    def objective(theta):
        nonlocal calls
        calls+=1;result=evaluate(theta,problem)
        return result['J'],result['gradient']
    def accepted(theta):
        nonlocal last
        last=theta.copy()
    jac=np.r_[np.zeros(m+1),np.ones(4)]
    constraint=dict(type='eq',fun=lambda t:float(t[m+1:].sum()-1),jac=lambda t:jac)
    try:
        result=minimize(objective,initial,method='SLSQP',jac=True,bounds=[(0,None)]*(m+1)+[(0,1)]*4,
            constraints=[constraint],callback=accepted,options=dict(maxiter=maxiter,ftol=ftol))
        point=evaluate(result.x,problem);certificate=kkt(result.x,point['gradient'],m)
        passed=bool(result.success and certificate['feasibility']<=min(gtol,1e-10) and certificate['projected_gradient_inf']<=gtol)
        theta=result.x.copy();theta.setflags(write=False)
        return dict(status='STATIONARY' if passed else 'NUMERICAL_OR_KKT_FAILURE',passed=passed,fitted=passed,
            theta=theta,J=point['J'],initial_J=evaluate(initial,problem)['J'],gradient=point['gradient'],
            certificate=certificate,iterations=int(result.nit),calls=calls,scipy_status=int(result.status),
            optimizer_runs=1,global_minimum_claimed=False,policies_optimal=False,source_adapter=False)
    except (ArithmeticError,ValueError,RuntimeWarning,np.linalg.LinAlgError) as error:
        return dict(status='NUMERICAL_FAILURE',passed=False,fitted=False,theta=last,
                    reason=type(error).__name__+':'+str(error),optimizer_runs=1,calls=calls)


def fit51(problems,**numerical_options):
    if set(problems)!=TASKS or any(problem.task!=task for task,problem in problems.items()):
        raise ValueError('LEARNER_EXACT51_TASKS')
    return {task:fit(problems[task],**numerical_options) for task in sorted(TASKS)}
