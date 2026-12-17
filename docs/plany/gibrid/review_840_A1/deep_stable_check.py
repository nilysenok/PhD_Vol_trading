"""Independent technical-recovery pure check; no new scientific decoders."""
from hashlib import sha256
import ast
import json
from pathlib import Path
import subprocess
import numpy as np
from . import deep_pure_check as independent
from docs.plany.gibrid.deep_840_A1_stable_math import maths, attribution, stationary, losses

R=Path(__file__).resolve().parents[4]
D=R/'docs/plany/gibrid'
P=D/'deep_840_A1_stable_math'
V=D/'review_840_A1'


def run():
    lock=json.loads((P/'CODE_LOCK.json').read_text())
    for rel,value in lock['files'].items(): assert sha256((R/rel).read_bytes()).hexdigest()==value
    snapshot=json.loads((P/'ORIGINAL_STOP_SNAPSHOT.json').read_text())
    for rel,value in snapshot['original_diagnostics_files_sha256'].items():
        assert sha256((R/rel).read_bytes()).hexdigest()==value
    assert len(snapshot['original_diagnostics_files_sha256'])==4
    for path in P.glob('*.py'):
        tree=ast.parse(path.read_text())
        assert not any(isinstance(n,ast.BinOp) and isinstance(n.op,ast.MatMult) for n in ast.walk(tree))
        assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
            and n.func.attr in ('filterwarnings','simplefilter','catch_warnings') for n in ast.walk(tree))
    independent.st,independent.at,independent.lo=stationary,attribution,losses
    assert independent.run()['passed']
    rng=np.random.default_rng(1840)
    x=rng.uniform(-1,1,(1037,3));b=np.array([.13,-.22,.07])
    expected=np.array([sum(float(a)*float(z) for a,z in zip(row,b)) for row in x])
    np.testing.assert_allclose(maths.row_dot(x,b),expected,atol=1e-14,rtol=0)
    np.testing.assert_array_equal(maths.row_dot(np.empty((0,3)),b),np.empty(0))
    subprocess.run(['python3','-W','error','-m','docs.plany.gibrid.deep_840_A1_stable_math.synthetic'],cwd=R,check=True,capture_output=True)
    return dict(passed=True,preparation_only=True,code_digest=lock['code_digest'],
        code_lock_sha256=sha256((P/'CODE_LOCK.json').read_bytes()).hexdigest(),
        same_quality_auth_sha256=lock['same_quality_auth_sha256'],
        original_stop_snapshot_sha256=sha256((P/'ORIGINAL_STOP_SNAPSHOT.json').read_bytes()).hexdigest(),
        independent_pure_identities_passed=True,original_four_files_preserved=True,
        no_matmul_or_warning_filters_in_recovery=True,
        prior_authorized_operand_probe='docs/plany/gibrid/review_840_A1/deep_operand_validation.json',
        prior_operand_probe_sha256=sha256((V/'deep_operand_validation.json').read_bytes()).hexdigest(),
        prior_operand_probe_HEAD_feature_rows=1037,prior_operand_probe_Y_or_loss_reads=0,
        actual_HEAD_reads_in_this_pure_check=0,actual_Y_reads=0,actual_loss_reads=0,actual_source_reads=0,
        fits=0,new_forecasts=0,scientific_rule_changes=0,tolerance_changes=0,
        source_model_admission=False,final_admission=False)


if __name__=='__main__':
    result=run()
    (V/'deep_stable_math_validation.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result,sort_keys=True))
