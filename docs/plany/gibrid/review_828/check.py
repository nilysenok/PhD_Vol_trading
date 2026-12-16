"""Certify and independently solve all exported K831 training tasks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from independent import objective,solve

BASE=Path(__file__).resolve().parents[1]/'early_828'


def main():
    paths=sorted(p for p in BASE.glob('*.npz') if not p.name.startswith(('issue_','evaluate_')))
    assert len(paths)==108,len(paths)
    rows=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as d:
            x,i,r,v,active,beta,loss,gap=[d[k] for k in ('x','i','r','v','active','beta','loss','gap')]
        use=active[i]
        value,g=objective(beta.ravel(),x[use],i[use],r[use],v[use]);g=g.reshape(17,3)
        certificate=float(np.sum(g[active]*beta[active])+.5*np.sum(np.max(abs(g[active]),axis=1))) if active.any() else 0.
        assert abs(beta).sum(1).max()<=.5+1e-10
        assert np.max(abs(beta[~active]),initial=0.)<=1e-12
        np.testing.assert_allclose(value,loss,atol=1e-9,rtol=1e-9)
        np.testing.assert_allclose(max(0,certificate),gap,atol=1e-9,rtol=1e-9)
        assert -1e-8<=certificate<=1e-6*max(1.,abs(value))
        other,ov,og=solve(x,i,r,v,active)
        # Strong convexity bounds coefficient discrepancies by the sum of gaps.
        diff=float(np.sum((other-beta)**2))
        assert diff<=(max(0,certificate)+max(0,og))/11+1e-11
        assert abs(value-ov)<=max(certificate,og,0)+1e-9
        rows.append(dict(file=path.name,loss=value,gap=certificate,independent_loss=ov,
                         independent_gap=og,max_beta_diff=float(abs(other-beta).max())))
        print(path.name,flush=True)
    pd.DataFrame(rows).to_csv(Path(__file__).with_name('training.csv'),index=False)
    Path(__file__).with_name('validation.json').write_text(json.dumps(dict(tasks=len(rows),passed=True))+'\n')


if __name__=='__main__':main()
