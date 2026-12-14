"""Two synthetic archives, including both q, plus negative guard checks."""
import tempfile
from pathlib import Path
from c117_generated import markets, synthetic_provenance
from plateau117_run import stage, run, ROLES, PAIR, bindings, proof_guard, BASE
from plateau117_parity import parity


def check():
    before = bindings()
    proof_guard(BASE.parent/'state/c117_pipeline_parent01/proof.json')
    try:
        run('author','')
    except PermissionError:
        pass
    else:
        raise AssertionError('missing GO accepted')
    with tempfile.TemporaryDirectory() as d:
        roots = [Path(d)/r for r in ROLES]
        for role,root in zip(ROLES,roots):
            full = markets()[0]
            starts = []
            stage(root,role,full,synthetic_provenance(full),lambda k,e:starts.append(k),lambda:None)
            assert starts==list(PAIR)
        print(parity(roots))
        try:
            parity(roots[::-1])
        except ValueError as e:
            assert 'plateau inventory' in str(e)
        else:
            raise AssertionError('role mismatch')
        with (roots[0]/'result.json').open('a') as f:
            f.write(' ')
        try:
            parity(roots)
        except ValueError:
            pass
        else:
            raise AssertionError('bad result accepted')
    assert before==bindings()
    print('PASS',before)


if __name__=='__main__':
    check()
