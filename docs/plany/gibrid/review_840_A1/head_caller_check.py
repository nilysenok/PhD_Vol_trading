"""Independent HEAD static/pure seal. Invented data only; no artifact readers."""
from hashlib import sha256
import ast
import json
from pathlib import Path
import subprocess
import numpy as np
from . import head_reference as own
from models_v2.gl3v.gibrid import a1_fit_math840 as primary, a1_head840 as head
from models_v2.gl3v.gibrid.codec839 import decode

REPO = Path(__file__).resolve().parents[4]
DOC = REPO/'docs/plany/gibrid/prospective_840_A1'
HERE = Path(__file__).resolve().parent


def run():
    lock_path = DOC/'HEAD_CALLER_CODE_LOCK.json'
    lock = json.loads(lock_path.read_text())
    for relative, expected in lock['files'].items():
        assert sha256((REPO/relative).read_bytes()).hexdigest() == expected
    assert json.loads((DOC/'HEAD_READ_AUTH.json').read_text())['read_allowed'] is False
    entry = ast.parse((REPO/'models_v2/gl3v/gibrid/a1_fit840.py').read_text())
    fn = next(n for n in entry.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    assert isinstance(fn.body[0], ast.Assign)
    assert isinstance(fn.body[0].value, ast.Call) and fn.body[0].value.func.id == 'preflight'
    certs = 0
    for m in (9, 17):
        index = np.repeat(np.arange(m), 23)
        n = len(index)
        origins = np.datetime64('2015-01-01') + (np.arange(n) % 31).astype('timedelta64[D]')
        j = np.arange(n)
        x = np.column_stack((np.sin(j*.13), np.cos(j*.17), np.sin(j*.29)))
        ratio = np.exp(.08*x[:, 0]-.03*x[:, 1]+.04*x[:, 2])
        specs = {r: head.design(index, origins, x, r) for r in head.RULES}
        independent = {r: own.design(index, origins, x, r) for r in head.RULES}
        assert specs['S']['D'] == 31
        for rule in head.RULES:
            for k in ('x', 'weights', 'pen', 'take', 'ids'):
                np.testing.assert_array_equal(specs[rule][k], independent[rule][k])
        np.testing.assert_array_equal(head.rank_gate(*specs.values())['ranks'], [1, 1])
        result, params = primary.fit('FULL', specs, ratio)
        for rule in head.RULES:
            beta = decode({k[len(rule)+1:]: v for k, v in result.items() if k.startswith(rule+'_beta_decimal')})
            X, w, p = (specs[rule][k] for k in ('x', 'weights', 'pen'))
            g = own.mp_gradient(X, ratio, w, p, beta)
            assert max(abs(z) for z in g) <= 1e-11
            independent_beta = np.array(own.solve(X, ratio, w, p), float)
            np.testing.assert_allclose(np.array(beta, float), independent_beta, atol=1e-11, rtol=0)
            certs += 1
        fitted, fallback = primary.fit('C_ONLY', specs, ratio)
        assert bool(fitted['fitted_C']) and not bool(fitted['fitted_H']) and not bool(fitted['fitted_S'])
        assert fitted['S_beta_decimal'].size == fitted['H_certificate'].size == 0
        anchor = np.ones(34); ready = np.ones(34, bool); ready[0] = False
        query = np.tile(x[:2], (17, 1)); query[0] = np.nan
        values, eta = head.predict_with_policy('C_ONLY', fallback, anchor, np.tile(np.arange(17), 2), query, ready)
        for k in (1, 2, 3): np.testing.assert_array_equal(values[0], values[k])
        assert (values[:, 0] == 1).all()
    commands = []
    for module in ('head_guard_synthetic', 'head_synthetic'):
        cmd = ['python3', '-W', 'error', '-m', 'docs.plany.gibrid.prospective_840_A1.'+module]
        subprocess.run(cmd, cwd=REPO, check=True, capture_output=True)
        commands.append(module)
    payload = dict(passed=True, preparation_only=True, head_caller_code_lock_sha256=sha256(lock_path.read_bytes()).hexdigest(),
        independent_synthetic_minima=certs, primary_fixtures=commands, source_reads=0, artifact_arrays_read=0,
        historical_targets_read=0, head_fit_authorized=False, quality_allowed=False, final_allowed=False)
    (HERE/'head_caller_validation.json').write_text(json.dumps(payload, indent=2, sort_keys=True)+'\n')
    print(json.dumps(payload, sort_keys=True))


if __name__ == '__main__': run()
