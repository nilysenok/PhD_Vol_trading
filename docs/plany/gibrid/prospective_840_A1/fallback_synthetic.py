"""One v2 C_ONLY fixture covering all valid cut policies; no real readers."""
import numpy as np
from models_v2.gl3v.gibrid import a1_head840 as h, a1_bank840 as bank


def run():
    index = np.repeat(np.arange(9), 22)
    t = np.tile(np.arange(22), 9)
    x = np.column_stack((np.sin(t/3.), np.cos(t/5.+index), np.sin(t/2.+index/3.)))
    spec = h.design(index, t, x, 'C')
    beta, cert = h.solve(spec['x'], np.exp(.1*x[:, 0]), spec['weights'], spec['pen'])
    assert cert['gradient_inf'] <= 1e-11
    parameters = {'C': h.unpack(beta, spec)}
    anchor, names, ready = np.ones(9), np.arange(9), np.ones(9, bool)
    for ranks in ([0, 0], [0, 1], [1, 0]):
        assert h.policy(9, ranks) == 'C_ONLY'
        issued, eta = h.predict_with_policy('C_ONLY', parameters, anchor, names, x[:9], ready)
        for row in range(1, 4):
            np.testing.assert_array_equal(issued[0], issued[row])
            np.testing.assert_array_equal(eta[0], eta[row])
    assert h.policy(9, [1, 1]) == 'FULL'
    assert h.policy(8, [0, 0]) == 'COLD_LJ'
    issued, _ = h.predict_with_policy('COLD_LJ', {}, anchor, names, x[:9], ready)
    np.testing.assert_array_equal(issued, np.ones((4, 9)))
    arrays = dict(train_i=index, train_s=t, train_x=x,
                  query_ready=np.zeros((3, 17), bool), query_x=np.full((3, 17, 3), np.nan))
    detail = bank.potential(arrays)
    assert str(detail['head_policy']) == 'FULL' and not bool(detail['potential'])
    zero = dict(x=np.zeros((2, 1)), weights=np.ones(2), take=np.arange(2))
    try:
        h.rank_gate(zero, zero, zero)
    except ArithmeticError as exc:
        assert str(exc) == 'INVALID_ANCHORED_SCALE'
    else:
        raise AssertionError('INVALID_SCALE_MUST_STOP_NOT_FALLBACK')
    print('PASS: v2C_ONLY all3rankfails, Cbitwise4, coldnofit, queryshortageFULL, invalidscaleSTOP; historical0')


if __name__ == '__main__':
    run()
