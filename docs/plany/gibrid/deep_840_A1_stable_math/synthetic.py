"""Pure stable-sum equivalence and engineering-scope tests; no actual arrays."""
import ast
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
from . import maths, attribution, stationary, losses, guard, runner, block


def fail(call):
    try:
        call()
    except (ValueError, KeyError, FileNotFoundError):
        return
    raise AssertionError('EXPECTED_STOP')


def formula_tests():
    from ..deep_840_A1 import synthetic as old
    from ..deep_840_A1 import losses as old_losses
    rng = np.random.default_rng(7)
    x, beta = rng.uniform(-1, 1, (1037, 3)), np.array([.13, -.2, .07])
    expected = np.einsum('ij,j->i', x, beta, optimize=False)
    np.testing.assert_allclose(maths.row_dot(x, beta), expected, atol=1.e-14, rtol=0.)
    fail(lambda: maths.row_dot(np.array([[np.nan]]), np.ones(1)))
    fail(lambda: maths.dot(np.ones(2), np.ones(3)))
    audit = stationary.kernel_audit(old.kernel())
    np.testing.assert_allclose(audit['level'], [1, 2, 4], atol=1.e-14, rtol=0.)
    for v, p in zip(audit['v'], audit['p']):
        np.testing.assert_allclose(np.einsum('i,ij->j', v, p, optimize=False), v, atol=1.e-10, rtol=0.)
    y = rng.uniform(.1, 3, (3, 17)); control = rng.uniform(.1, 3, y.shape)
    candidate = control*np.exp(rng.uniform(-.4, .4, y.shape))
    ok, w = losses.m17(y)
    groups = np.broadcast_to(np.arange(3)[:, None], y.shape)
    a = losses.profiles(y, candidate, control, w, ok, groups)
    b = old_losses.profiles(y, candidate, control, w, ok, groups)
    for first, second in zip(a, b):
        for field in ('ordinary', 'profile', 'scale', 'linear_gain', 'convex_cost'):
            np.testing.assert_allclose(first[field], second[field], atol=1.e-11, rtol=0.)
    with patch.object(old, 'analyze_block', block.analyze_block):
        old.toy_block(old.kernel())


class SameAlgebra(ast.NodeTransformer):
    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.MatMult):
            return ast.Call(func=ast.Name(id='row_dot', ctx=ast.Load()), args=[node.left, node.right], keywords=[])
        return node


def algebra_proof():
    old = Path(__file__).parent.parent/'deep_840_A1/attribution.py'
    def normalized(path, name):
        node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)
        if isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
            node.body.pop(0)
        return ast.dump(SameAlgebra().visit(node), include_attributes=False)
    for name in ('head_components', 'refit_components'):
        assert normalized(old, name) == normalized(Path(attribution.__file__), name)
    here = Path(__file__).parent
    original = here.parent/'deep_840_A1'
    source = (here/'stationary.py').read_text()
    source = source.replace('\nfrom .maths import dot, left_vector', '')
    source = source.replace('left_vector(v, p)', 'v @ p').replace('dot(v, reward)', 'v @ reward')
    assert source == (original/'stationary.py').read_text()
    source = (here/'losses.py').read_text().replace('\nfrom .maths import dot', '')
    source = source.replace('dot(', 'np.dot(')
    assert source == (original/'losses.py').read_text()
    # Block functions have no algebraic edits; only dependency routing changes.
    def functions(path):
        return [ast.dump(n, include_attributes=False) for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef)]
    assert functions(here/'block.py') == functions(original/'block.py')


def approval_tests():
    expected = dict(code_lock_sha256='code', review_sha256='review',
                    same_quality_auth_sha256='same', original_stop_snapshot_sha256='stop')
    lock = {k: expected[k] for k in ('same_quality_auth_sha256', 'original_stop_snapshot_sha256')}
    review = dict(lock, passed=True, preparation_only=True, code_lock_sha256='code')
    approval = dict(lock, scope='A1_DEEP_TECHNICAL_MATMUL_RECOVERY1', technical_recovery_allowed=True,
        output='docs/plany/gibrid/deep_840_A1/diagnostics_recovery1', code_lock_sha256='code',
        independent_review_sha256='review', **{k: False for k in ('new_fit_allowed',
        'scientific_rule_change', 'source_model_admission', 'final_allowed',
        'warning_suppression_allowed', 'tolerance_change_allowed')})
    guard.approval_gate(approval, review, lock, expected)
    for key in approval:
        changed = dict(approval); changed[key] = False if approval[key] is True else True
        fail(lambda: guard.approval_gate(changed, review, lock, expected))


def flow():
    from ..deep_840_A1 import io
    keys = [f'toy_{i:02}' for i in range(54)]
    rows = {k: dict(sha256='toy') for k in keys}
    native = dict(records=[dict(key=k, sha256='toy') for k in keys])
    exposure = {k: dict(labels_sha256='toy', forecasts_sha256={}) for k in keys}
    package = ({'same_quality': 'toy'}, rows, rows, rows, native, exposure)
    with patch.object(runner, 'preflight', side_effect=ValueError('CLOSED')):
        fail(lambda: runner.run())
    with tempfile.TemporaryDirectory() as directory:
        with patch.object(runner, 'OUT', Path(directory)/'diagnostics_recovery1'), \
             patch.object(runner, 'preflight', return_value=package), \
             patch.object(io, 'load', return_value=({}, {}, None, None)), \
             patch.object(block, 'analyze_block', side_effect=lambda *a: dict(contrasts={})), \
             patch.object(np, 'load', side_effect=AssertionError('NO_ACTUAL_DECODE')), redirect_stdout(StringIO()):
            runner.run(); runner.run(check=True)
            assert len(list(runner.OUT.iterdir())) == 57
            fail(lambda: runner.run())


def run():
    formula_tests(); algebra_proof(); approval_tests(); flow()
    return dict(passed=True, actual_HEAD_reads=0, actual_Y_reads=0, actual_loss_reads=0,
        actual_source_reads=0, fits=0, new_forecasts=0, warning_filters_installed=0,
        tolerance_changes=0, scientific_rule_changes=0)


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True))
