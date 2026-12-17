"""Independent artificial personal-clock parity; no sources/fit/history readers."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import reference as R


def same(a, b, atol=1e-12):
    np.testing.assert_allclose(a, b, atol=atol, rtol=2e-12)


def fixture(names):
    dim = names + 1
    phi = np.linspace(-.75, .85, dim)
    q = np.linspace(.015, .03, dim)
    loading = np.column_stack((np.linspace(-.2, .3, names), np.eye(names)))
    mean = np.linspace(-.3, .2, dim)
    covariance = .04 * np.eye(dim) + .002 * np.ones((dim, dim))
    p = SimpleNamespace(alpha=np.linspace(-.3, .3, names), phi=phi,
        innovation=q, stationary=q/(1-phi**2), loading=loading)
    return p, mean, covariance


def means(p, m, P, distances):
    return np.array([R.future_mean(p.alpha,p.phi,p.innovation,p.loading,m,P,int(d))
                     for d in distances])


def run():
    from models_v2.gl3v.gibrid.dynamic_joint_a import arrival, tail
    rng = np.random.default_rng(842)
    cases = []
    for names in (1, 17):
        p, m, P = fixture(names)
        reference_sup = R.maximum_mean(p.alpha,p.phi,p.innovation,p.loading,m,P)
        same(np.exp(tail.log_mean_sup(p,m,P)), reference_sup)
        for distance in (1, 5, 22, 111):
            value = R.future_mean(p.alpha,p.phi,p.innovation,p.loading,m,P,distance)
            same(np.exp(tail.log_point_mean(p,m,P,distance)),value)
            assert (value <= reference_sup).all()
        origin = int(np.datetime64('2016-01-08','D').astype(int))  # Friday
        weekday = rng.uniform(.15,.85,(names,7))
        weekday[0] = [1,1,1,1,1,0,0]
        if names == 17:
            weekday[1] = [0,0,0,0,0,1,1]
        log_counts = np.full((names,22),-np.inf)
        log_counts[:,0] = 0
        for day in range(1,9):
            log_counts, log_mass, log_tail = arrival.advance(log_counts,weekday[:,(origin+day+3)%7])
            for i in range(names):
                _, probability = R.weekday_probabilities(origin,weekday[i],day)
                for j,h in enumerate((1,5,22)):
                    mass,residual = R.enumerate_paths(probability,h)
                    same(np.exp(log_mass[i,j]),mass[-1])
                    same(np.exp(log_tail[i,j]),residual)
        # Constant probabilities: closed negative-binomial weights, all h.
        pi = np.repeat(np.linspace(.45,.8,names)[:,None],7,axis=1)
        result = arrival.integrate(p,m,P,origin-3,origin,pi,1e-8,1e-8,400)
        used = result['days_used']
        assert result['mean_vectors_evaluated'] == used
        assert result['last_integrated_day'] == origin+used
        assert not result['renormalized'] and not result['source_adapter']
        forecast = means(p,m,P,np.arange(1,used+1)+3)
        expected = np.empty((names,3))
        for i in range(names):
            for j,h in enumerate((1,5,22)):
                probability,residual = R.constant_negative_binomial(pi[i,0],h,used)
                expected[i,j] = float(probability @ forecast[:,i])
                same(result['tail_probability'][i,j],residual)
        same(result['forecasts'],expected)
        # Longer independent integration encloses the same infinite expectation.
        longer = used + 120
        extended = means(p,m,P,np.arange(1,longer+1)+3)
        for i in range(names):
            for j,h in enumerate((1,5,22)):
                probability,residual = R.constant_negative_binomial(pi[i,0],h,longer)
                partial_long = float(probability @ extended[:,i])
                assert partial_long >= expected[i,j]-1e-12
                upper_long = partial_long + reference_sup[i]*residual
                assert upper_long <= expected[i,j] + np.exp(result['log_error_bound'][i,j])+1e-12
        same(np.exp(result['log_error_bound']),reference_sup[:,None]*result['tail_probability'])
        same(np.exp(result['log_relative_error_bound']),
             reference_sup[:,None]*result['tail_probability']/expected)
        assert (np.exp(result['log_error_bound']) <= 1e-8).all()
        assert (np.exp(result['log_relative_error_bound']) <= 1e-8).all()
        # Deterministic weekdays/weekends: first h STRICTLY AFTER Friday.
        deterministic = np.tile([1,1,1,1,1,0,0],(names,1))
        deterministic[-1] = [0,0,0,0,0,1,1]
        exact = arrival.integrate(p,m,P,origin-3,origin,deterministic,1e-12,1e-12,100)
        target_days = []
        for i in range(names):
            dates, probability = R.weekday_probabilities(origin,deterministic[i],100)
            target = np.flatnonzero(probability == 1)[np.array([1,5,22])-1]+1
            target_days.append(target.tolist())
            for j,d in enumerate(target):
                value = R.future_mean(p.alpha,p.phi,p.innovation,p.loading,m,P,int(d)+3)[i]
                same(exact['forecasts'][i,j],value)
        assert np.isneginf(exact['log_tail_probability']).all()
        assert exact['days_used'] == max(max(x) for x in target_days)
        # h1 is one point, never sum of earlier/later points or cutoff renorm.
        constant = SimpleNamespace(**vars(p))
        constant.alpha = np.zeros(names)
        constant.loading = np.zeros_like(p.loading)
        unit = arrival.integrate(constant,m,P,origin-1,origin,pi,.05,.05,400)
        same(unit['forecasts'],1-unit['tail_probability'])
        assert (unit['forecasts'] <= 1+1e-12).all()  # log-sum roundoff
        assert (unit['forecasts'][:,2] < 1).all()
        assert (unit['tail_probability'] > 0).any()
        # No partial forecast on impossible clock/resource failure/current state.
        for probabilities,cap in ((np.zeros_like(pi),400),(pi,1)):
            try:
                arrival.integrate(p,m,P,origin-1,origin,probabilities,1e-8,1e-8,cap)
            except (ValueError,arrival.IntegrationStop):
                pass
            else:
                raise AssertionError('unqualified partial forecast returned')
        try:
            arrival.integrate(p,m,P,origin,origin,pi,1e-8,1e-8,400)
        except ValueError:
            pass
        else:
            raise AssertionError('today treated as past')
        cases.append(dict(names=names,constant_days=used,
            deterministic_days=exact['days_used'],target_offsets=target_days))
    result = dict(passed=True,cases=cases,source_reads=0,actual_fits=0,
        statement='synthetic model tail bounds; floating point parity is not directed-rounding certification')
    (Path(__file__).with_name('RESULT.json')).write_text(json.dumps(result,indent=2)+'\n')
    print('PASS independent enumeration/NB/Gaussian/sup/strictclock/tail/no-renorm/resourceSTOP 1+17names')


if __name__ == '__main__':
    run()
