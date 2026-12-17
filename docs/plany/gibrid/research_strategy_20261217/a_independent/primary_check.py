"""Primary is imported only here for comparison to independently built MVN."""
import numpy as np
from . import reference as r
from .check import close, fixture, reduction
from models_v2.gl3v.gibrid.dynamic_joint_a import parameters as p
from models_v2.gl3v.gibrid.dynamic_joint_a import filter as f, objective as o
from models_v2.gl3v.gibrid.dynamic_joint_a.maths import point_mean


def encode(law, location):
    n = len(law.alpha)
    lower = np.linalg.cholesky(law.measurement)
    packed = [np.log(lower[i, j]) if i == j else lower[i, j]
              for i in range(n) for j in range(i + 1)]
    return np.r_[law.alpha-location, law.loading[:, 0],
                 np.arctanh(np.diag(law.transition)),
                 np.log(np.diag(law.innovation)[1:]), packed]


def batches(logs, known, split=False):
    answer = []
    for day, (row, mask) in enumerate(zip(logs, known)):
        marks = [(int(i), 'POSITIVE', float(np.exp(row[i]))) for i in np.flatnonzero(mask)]
        marks += [(int(i), 'INVALID', object()) for i in np.flatnonzero(~mask)]
        if split:
            answer += [(day, marks[::2]), (day, marks[1::2])]
        else:
            answer.append((day, marks))
    return answer


def compare(law, logs, known, split=False):
    location = law.alpha + .1
    theta = encode(law, location)
    result = o.evaluate(theta, location, batches(logs, known, split), tau=1.37)
    direct = r.stacked(law, logs, known, 0)
    mean, covariance = f.posterior(result['parameters'], result['state'])
    close(result['nll'], direct['nll_rv'])
    close(result['J'], r.penalized(direct['nll_rv'], theta, 1.37))
    close(mean, direct['mean']); close(covariance, direct['variance'])
    assert len(result['state'].seen) == logs.size
    for steps in (1, 5, 22):
        close(point_mean(result['parameters'], mean, covariance, steps),
              r.stacked(law, logs, known, steps)['point'])
    return result


def run():
    law, logs, known = fixture()
    cases = 0
    for mask in (known, np.ones_like(known), np.zeros_like(known)):
        a = compare(law, logs, mask); b = compare(law, logs, mask, True)
        close(a['nll'], b['nll']); close(a['state'].mean, b['state'].mean)
        close(a['state'].covariance, b['state'].covariance)
        cases += 2
    # Exact canonical decode, full-R null embedding and standalone diagonal law.
    location = law.alpha + .1; theta = encode(law, location)
    decoded = p.decode(theta, location)
    close(decoded.measurement, law.measurement); close(decoded.loading, law.loading)
    null_theta = p.null_embedding(theta, 17)
    null_h = law.loading.copy(); null_h[:, 0] = 0
    null_phi = np.diag(law.transition).copy(); null_phi[0] = 0
    null_q = np.diag(law.innovation).copy(); null_q[0] = 1
    null = r.make(law.alpha, null_phi, null_q, null_h, law.measurement)
    result = o.evaluate(null_theta, location, batches(logs, known), 1.37)
    close(result['nll'], r.stacked(reduction(null, 0), logs, known)['nll_rv'])
    close(result['J'], r.penalized(result['nll'], null_theta, 1.37)); cases += 1
    for index in (0, 4):
        phi = np.diag(law.transition).copy(); phi[index] = 0
        q = np.diag(law.innovation).copy()
        if index == 0:
            q[0] = 1.  # Canonical Var(z)=1 also in the iid limit.
        white = r.make(law.alpha, phi, q, law.loading, law.measurement)
        result = compare(white, logs, known)
        mean, covariance = f.posterior(result['parameters'], result['state'])
        quotient = reduction(white, index)
        close(result['nll'], r.stacked(quotient, logs, known)['nll_rv'])
        for steps in (1, 5, 22):
            close(point_mean(result['parameters'], mean, covariance, steps),
                  r.stacked(quotient, logs, known, steps)['point'])
        cases += 1
    # Source-unit equivariance keeps original centered coordinates and penalty.
    units = np.linspace(-2., 2., 17)
    shifted = o.evaluate(theta, location+units, batches(logs+units, known), 1.37)
    original = o.evaluate(theta, location, batches(logs, known), 1.37)
    close(shifted['penalty'], original['penalty'])
    close(shifted['nll']-original['nll'], np.broadcast_to(units, logs.shape)[known].sum())
    mirror = theta.copy(); mirror[17:34] *= -1
    close(o.evaluate(mirror, location, batches(logs, known), 1.37)['J'], original['J'])
    old_state = original['state']; old_bytes = old_state.mean.tobytes()
    future = f.receive(decoded, old_state, len(logs), [(0, 'POSITIVE', 1e30)])
    assert future is not old_state and old_state.mean.tobytes() == old_bytes
    for day, marks in ((len(logs)-1, [(0, 'POSITIVE', 1.)]),
                       (-1, [(0, 'POSITIVE', 1.)])):
        try:
            f.receive(decoded, old_state, day, marks)
        except ValueError:
            pass
        else:
            raise AssertionError('duplicate/noncausal receipt accepted')
    cases += 3
    return dict(passed=True, primary_comparison_cases=cases, names=17, states=18,
                full_stacked_mvn_oracle=True, actual_source_reads=0, optimizer_runs=0)


if __name__ == '__main__':
    print(run())
