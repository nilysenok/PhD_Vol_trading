"""Independent fixed A1 diagnostic identities, invented arrays only."""
from hashlib import sha256
import ast
import json
import math
import subprocess
from pathlib import Path
import numpy as np
from docs.plany.gibrid.deep_840_A1 import stationary as st, attribution as at, losses as lo
from docs.plany.gibrid.deep_840_A1.mixing import terminal

REPO = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
PACKAGE = REPO/'docs/plany/gibrid/deep_840_A1'


def run():
    rng = np.random.default_rng(840)
    n = 11
    y = np.exp(rng.uniform(-2, 2, (n, 17)))
    y[0, :3] = np.nan
    control = np.exp(rng.uniform(-1, 1, y.shape))
    candidate = control*np.exp(rng.uniform(-.6, .6, y.shape))
    ok, w = lo.m17(y)
    detail = lo.cells(y, candidate, control, w, ok)
    direct = np.zeros(y.shape)
    rc, rr = y[ok]/candidate[ok], y[ok]/control[ok]
    direct[ok] = w[ok]*(rc-np.log(rc)-rr+np.log(rr))
    np.testing.assert_allclose(detail['ordinary_delta'], direct, atol=1e-14, rtol=0)
    assert detail['convex_cost'].min() >= -1e-16
    assert (detail['linear_gain'][ok] < 0).any() and (detail['linear_gain'][ok] > 0).any()
    for grouping in (np.arange(n)[:, None], np.arange(n*17).reshape(n, 17)%5):
        rows = lo.profiles(y, candidate, control, w, ok, grouping)
        np.testing.assert_allclose(sum(r['profile']+r['scale'] for r in rows), direct.sum(), atol=1e-13, rtol=0)
        for row in rows:
            take = ok & (np.broadcast_to(grouping, y.shape).astype(str) == row['group'])
            wc = w[take]; mass = sum(wc)
            ar, br = sum(wc*y[take]/candidate[take]), sum(wc*y[take]/control[take])
            b = np.log(candidate[take]/control[take])
            np.testing.assert_allclose(row['profile'], mass*np.log(ar/br)+sum(wc*b), atol=1e-13, rtol=0)
        remaining = lo.concentration(rows)['removed']
        for rec in remaining:
            expected = -sum(r['ordinary'] for r in rows if r['group'] not in rec['groups'])
            np.testing.assert_allclose(rec['remaining_gain'], expected, atol=1e-13, rtol=0)
    equal = lo.cells(y, control, control, w, ok)
    for key in ('linear_gain','convex_cost','ordinary_delta'): np.testing.assert_array_equal(equal[key], 0)
    scaled = lo.cells(y*13, candidate*13, control*13, w, ok)
    np.testing.assert_allclose(scaled['ordinary_delta'], detail['ordinary_delta'], atol=1e-14, rtol=0)
    for base, level, residue in ((.1,.2,-.4),(.7,-.9,.8),(-.8,.9,-1.2),(0.,0.,0.)):
        got = at.cap_split(base, level, residue)
        np.testing.assert_allclose(got['actual'], np.clip(base+level+residue,-.5,.5)-np.clip(base,-.5,.5), atol=1e-15, rtol=0)
        np.testing.assert_allclose(got['stationary']+got['residual'],got['actual'],atol=1e-15,rtol=0)
    p = rng.random((22,22)); p /= p.sum(1)[:,None]
    v, _ = st.stationary(p)
    eigenvalues,eigenvectors = np.linalg.eig(p.T)
    other = eigenvectors[:,np.argmin(abs(eigenvalues-1))].real;other /= sum(other)
    np.testing.assert_allclose(v,other,atol=1e-12,rtol=0)
    rewards = np.stack([p*(1+i+np.arange(22)[:,None]/22) for i in range(3)])
    audit = dict(p=np.stack([p]*3), r=rewards, v=np.stack([v]*3),
                 level=np.array([v@r.sum(1) for r in rewards]))
    states = np.array([[0,1],[1,11],[0,7]]); bridge=np.array([0.,1.,.4]);ell=np.array([1.,2.,3.])
    basis=np.eye(22)[[0,21,6]]
    for h in (1,5,22):
        got=terminal(audit,states,bridge,ell,h)
        for rule in range(3):
            def multiply(left,right):
                return np.array([[math.fsum(float(a)*float(b) for a,b in zip(row,col)) for col in right.T] for row in left])
            law=(1-bridge[:,None])*basis+bridge[:,None]*multiply(basis,p)
            for _ in range(h-1): law=multiply(law,p)
            np.testing.assert_allclose(got['terminal_distribution'][:,rule],law,atol=1e-14,rtol=0)
            np.testing.assert_allclose(got['issued_formula'][:,rule],ell*(law@rewards[rule].sum(1)),atol=1e-13,rtol=0)
            np.testing.assert_allclose(got['terminal_TV'][:,rule],abs(law-v).sum(1)/2,atol=1e-14,rtol=0)
    levels = np.array([1.,2.,3.]); mu = np.exp(rng.normal(size=(31,3)))
    pieces = st.feature_split(mu, levels)
    np.testing.assert_allclose(pieces['stationary']+pieces['residual'],np.tanh(np.log(mu[:,1:]/mu[:,:-1])),atol=1e-15,rtol=0)
    records = [dict(branch='full',name='A',target_date='2016-04-04',origin='2016-04-01',h=h,gain=-.1) for h in (1,5,22)]
    registry = lo.episode_registry(records)
    assert len(registry)==1 and registry[0]['unique_event_count']==1 and 'total_gain' not in registry[0]
    pure_lock=json.loads((PACKAGE/'CODE_LOCK.json').read_text())
    pure_paths=[PACKAGE/name for name in sorted(pure_lock['files']) if name.endswith('.py')]
    for path in pure_paths:
        tree = ast.parse(path.read_text())
        calls = [node for node in ast.walk(tree) if isinstance(node,ast.Call)]
        assert not any(isinstance(c.func,ast.Name) and c.func.id in ('open','eval','exec','__import__') for c in calls)
    return dict(passed=True,preparation_only=True,actual_source_reads=0,actual_HEAD_reads=0,actual_Y_reads=0,
        actual_loss_reads=0,model_fits=0,new_forecasts=0,source_model_admission=False,final_admission=False,
        source_sha256={str(p.relative_to(REPO)):sha256(p.read_bytes()).hexdigest() for p in pure_paths})


if __name__ == '__main__':
    result=run()
    lock=json.loads((PACKAGE/'CODE_LOCK.json').read_text())
    for name,value in lock['files'].items(): assert sha256((PACKAGE/name).read_bytes()).hexdigest()==value
    subprocess.run(['python3','-W','error','-m','docs.plany.gibrid.deep_840_A1.synthetic'],cwd=REPO,check=True,capture_output=True)
    result.update(code_digest=lock['code_digest'],primary_pure_passed=True,
                  code_lock_sha256=sha256((PACKAGE/'CODE_LOCK.json').read_bytes()).hexdigest())
    encoded=json.dumps(result,indent=2,sort_keys=True)+'\n'
    target=HERE/'deep_pure_validation.json'
    if target.exists(): assert target.read_text()==encoded, 'PRESERVE_ORIGINAL_PURE_PROOF'
    else: target.write_text(encoded)
    print(json.dumps(result,sort_keys=True))
