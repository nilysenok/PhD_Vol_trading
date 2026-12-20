"""Finite-state prototype. No price data, fitting, DEV evaluation, or external inputs."""
import numpy as np


def renewal(enter, leave_first, leave_later):
    assert 0 <= min(enter, leave_first, leave_later) <= max(enter, leave_first, leave_later) <= 1
    return np.array([[1-enter, enter, 0.],
                     [leave_first, 0., 1-leave_first],
                     [leave_later, 0., 1-leave_later]])


def kernel(q, t, p):
    # The common chain runs even on a personal non-session.
    assert 0. < p <= 1. and q.shape == (3,3) and t.shape == (3,3,3)
    for m in (q,t):
        assert np.min(m) >= 0.
        np.testing.assert_allclose(m.sum(-1), 1., atol=1e-14, rtol=0.)
    trade = np.einsum('ac,cxz->axcz',q,t).reshape(9,9)
    absent = np.kron(q,np.eye(3))
    step = np.linalg.solve(np.eye(9)-(1.-p)*absent,p*trade)
    assert np.min(step) >= -1e-14
    np.testing.assert_allclose(step.sum(1),1.,atol=1e-12,rtol=0.)
    return trade, step


def direct(q,t,p,e,mean):
    # Condition on issuer i trading on s. The first step precedes all h targets.
    trade, step = kernel(q,t,p)
    assert e.shape == (9,) and np.min(e)>=0 and abs(e.sum()-1.)<1e-13
    assert mean.shape == (9,) and np.isfinite(mean).all() and mean.min()>0.
    on = (np.arange(9)%3)>0
    state = np.dot(e,trade)
    stay = np.dot(on*e,trade)*on
    result = []
    for h in range(1,23):
        state = np.dot(state,step)
        stay = np.dot(stay,step)*on
        expect = np.dot(state,mean)
        assert mean.min()-1.e-12 <= expect <= mean.max()+1.e-12
        result.append((expect, stay.sum(), state[on].sum()-stay.sum(), state[~on].sum()))
    result = np.array(result)
    assert result[:,1:].min()>-1e-12 and max(np.diff(result[:,1]))<1e-12
    np.testing.assert_allclose(result[:,1:].sum(1),1.,atol=1e-12,rtol=0.)
    return result


def joint_high(q,t,u,c,x,z):
    # Two recipients known to trade on the SAME next common date.
    a = t[:,x,1:].sum(1)
    b = u[:,z,1:].sum(1)
    return np.dot(q[c],a*b), np.dot(q[c],a)*np.dot(q[c],b)


def local(signal):
    # Only the arrival probability varies with the addressed, pre-origin signal.
    assert abs(signal) <= 1.
    return np.array([renewal(.09+.06*signal,.62,.48),
                     renewal(.34+.06*signal,.32,.18),
                     renewal(.24+.06*signal,.48,.26)])


def enumerate_step(q,t,p):
    # Independent summation over the exact number of missed personal sessions.
    out = np.zeros((9,9))
    by_day = np.eye(3)
    w = p
    for _ in range(160):
        by_day = np.dot(by_day,q)
        for a in range(3):
            for c in range(3):
                out[3*a:3*a+3,3*c:3*c+3] += w*by_day[a,c]*t[c]
        w *= 1-p
    assert w/p < 1e-15
    return out


def check():
    q = renewal(.14,.55,.18)
    e = np.eye(9)
    mu = np.outer([1.,2.,1.5],[1.,2.8,1.8]).ravel()
    panel = []
    error = 0.
    for i,probability in enumerate(np.linspace(.4,1.,17)):
        t = local(i/16.-.5)
        first, step = kernel(q,t,probability)
        slow = enumerate_step(q,t,probability)
        np.testing.assert_allclose(slow,step,atol=1e-14,rtol=0.)
        x = i%9
        actual = direct(q,t,probability,e[x],mu)
        panel.append(actual)
        for h in range(1,23):
            check_mean = first[x].dot(np.linalg.matrix_power(slow,h)).dot(mu)
            error = max(error,abs(check_mean-actual[h-1,0]))
    assert np.shape(panel)==(17,22,4) and error < 1.e-12
    # In a fully observed fixed background, two steps elapse before the first target.
    fast = renewal(.0,.75,.5)
    simple = np.repeat(fast[None],3,axis=0)
    seq = direct(q,simple,1.,e[1],mu)
    np.testing.assert_allclose(seq[:,1],.25*.5**np.arange(1,23),atol=1e-15,rtol=0.)
    assert np.max(seq[:,2]) < 1.e-14
    # Marginalizing the common factor twice gives the wrong joint probability.
    together, independent = joint_high(q,local(0),local(0),0,0,0)
    assert abs(together-independent-.14*.86*.25**2) < 1.e-14
    # Switch two senders, holding their aggregate and the recipient's own state fixed.
    z = np.zeros(16)
    z[0] = 1.
    weights = np.array([.5,.25]+[.25/14]*14)
    heard = [np.dot(weights-1/16,zz) for zz in (z,z[::-1])]
    a,b = (local(k) for k in heard)
    np.testing.assert_array_equal(a[:,1:],b[:,1:])
    gap = direct(q,a,.7,e[0],mu)[:,0]-direct(q,b,.7,e[0],mu)[:,0]
    assert gap[0]>0
    for t in (a,b):
        np.testing.assert_allclose(direct(q,t,.7,e[0],np.ones(9))[:,0],1.,rtol=0.,atol=1.e-13)
    # Identical current high indication, different common age.
    age = direct(q,a,1.,e[3],mu)[0,0]-direct(q,a,1.,e[6],mu)[0,0]
    assert abs(age) > 1.e-4
    q0 = renewal(.14,.3,.3)
    common_only = np.repeat(np.array([1.,2.,2.]),3)
    np.testing.assert_allclose(direct(q0,a,1.,e[3],common_only),direct(q0,a,1.,e[6],common_only))
    print("PASS synthetic 17 x 22, max absolute error",error,"joint",together,
          "independent",independent,"swap h1",gap[0],"age h1",age)


if __name__ == '__main__':
    assert __debug__
    check()
