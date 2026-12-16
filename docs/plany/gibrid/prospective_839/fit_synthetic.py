"""Pure fit-caller state machine fixtures, no real response/source readers."""
import ast
from pathlib import Path
from unittest.mock import patch
import numpy as np
from models_v2.gl3v.gibrid import core839 as core, codec839 as codec
from models_v2.gl3v.gibrid.fitcore839 import fit_issue, CERT
from models_v2.gl3v.gibrid.screen838 import metadata as r1_metadata
from models_v2.gl3v.gibrid.screen839 import metadata


def fixture(m, confounded=False):
    rng = np.random.default_rng(8396+m)
    n = 26*m
    index = np.repeat(np.arange(m), 26)
    origin = np.concatenate([np.arange(26)+i for i in range(m)])
    z, c, q = (rng.uniform(-1, 1, (n, k)) for k in (3, 3, 2))
    c = (c+1)/2
    if confounded:
        q = 2*c[:, :2]-1
    query_z = rng.uniform(-1, 1, (30, 17, 3)); query_z[:, m:] = np.nan
    query_z[0, 0] = np.nan
    query_c, query_q = rng.uniform(0, 1, (30, 3)), rng.uniform(-1, 1, (30, 2))
    known = np.ones(30, bool); known[1] = False
    valid, reason = np.ones((30, 17), bool), np.zeros((30, 17), int)
    reason[2, 1] = 4
    parent = np.ones((30, 17))
    old = r1_metadata(index, origin, z, c, q, origin//5, np.ones(n, bool),
        query_z, query_c, query_q, known, reason, parent, valid)
    arrays = dict(train_i=index, train_s=origin, train_z=z, train_c=c, train_q=q,
        query_z=query_z, query_c=query_c, query_q=query_q, query_source_known=known,
        query_pathreason=reason, query_LJ=parent, query_valid=valid, q0=np.zeros(2), **old)
    arrays.update(metadata(arrays))
    ratio = rng.lognormal(0, .3, n) if m >= 9 else np.empty(0)
    control = parent.copy(); control[arrays['eligible']] = np.exp(.1)
    return arrays, ratio, control


def main():
    for m, confounded in ((8, False), (9, False), (17, False), (17, True)):
        arrays, ratio, control = fixture(m, confounded)
        immutable = control.copy()
        original = core.solve
        with patch.object(core, 'solve', wraps=original) as spy:
            output = fit_issue(arrays, ratio, control)
            assert spy.call_count == (0 if m < 9 else (1 if confounded else 2))
        np.testing.assert_array_equal(output['forecasts'][0], immutable)
        np.testing.assert_array_equal(control, immutable)
        assert all(value.dtype.kind != 'O' for value in output.values())
        if m < 9:
            assert not output['fitted'].any() and np.isnan(output['certificate']).all()
            np.testing.assert_array_equal(output['forecasts'], 1.)
            continue
        for k, rule in enumerate(('I', 'S')):
            if not output['fitted'][k]:
                assert rule == 'S' and confounded
                assert output['certificate_scope'][k] == 'I_ONLY' and output['parameter_source'][k] == 'I'
                assert np.isnan(output['certificate'][k]).all() and not output['S_beta_decimal'].size
                np.testing.assert_array_equal(output['forecasts'][1], output['forecasts'][2])
                np.testing.assert_array_equal(output['forecasts'][1], output['forecasts'][3])
                continue
            payload = {key: output[rule+'_'+key] for key in ('beta_decimal', 'beta_decimal_precision')}
            beta = codec.decode(payload)
            problem = core.design(arrays['train_i'], arrays['train_s'], arrays['train_z'],
                arrays['train_c'], arrays['train_q'], arrays['active'], rule)
            replay = core.moments(problem['x'], ratio, problem['weights'], problem['pen'], beta)
            assert float(abs(replay['gradient']).max()) == output['certificate'][k, CERT.index('gradient_inf')] <= 1.e-11
        good = arrays['eligible']
        np.testing.assert_allclose((output['uncapped'][2]-output['uncapped'][3])[good],
            output['structural_delta_contrast'][good], atol=1.e-14)
    source = Path('models_v2/gl3v/gibrid/fit839.py').read_text()
    run = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    calls = [n for n in ast.walk(run) if isinstance(n, ast.Call)]
    first = min(n.lineno for n in calls if isinstance(n.func, ast.Name) and n.func.id == 'preflight')
    assert all(n.lineno > first for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == 'load')
    assert "verdict['global_potential_passed'] is True" in source
    assert "gates.potential.eq(1).all()" in source and "independent['potential_gates']" in source
    print('PASS: fit839 pure cold/noresponse/Cimmutable/codec-cert/I_ONLY/96maxsolvers/privateK/global-guard-before-reader')


if __name__ == '__main__':
    main()
