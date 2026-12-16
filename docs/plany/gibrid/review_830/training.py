"""Independent K833 ordinary minima and strong-convexity certificates."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from ordinary import objective,solve

BASE=Path(__file__).resolve().parents[1]/'early_830'/'training'


def main():
    paths=sorted(BASE.glob('*.npz'));assert len(paths)==270,len(paths)
    rows=[];prefix={};parents={}
    for tag in ('full','T2019'):
        with np.load(BASE.parent/f'prefix_{tag}.npz') as raw:prefix[tag]={k:raw[k] for k in raw.files}
        for h in (1,5,22):
            data=prefix[tag];parent=data['b'].copy()
            for path in (BASE.parent.parent/'early_828').glob(f'evaluate_{tag}_*_{h}.npz'):
                with np.load(path) as old:
                    at=np.searchsorted(data['s'],old['s']);np.testing.assert_array_equal(data['s'][at],old['s'])
                    parent[at]=old['L_J']
            parents[tag,h]=parent
    for path in paths:
        tag,block,h,rule=path.stem.split('_');h=int(h);hz=(1,5,22).index(h)
        with np.load(path) as a:
            x,i,r,beta=[a[k] for k in ('x','i','r','beta')]
            assert (a['v'][:,2]<a['cut']).all()
            data=prefix[tag];at=np.searchsorted(data['s'],a['s'])
            np.testing.assert_array_equal(data['s'][at],a['s'])
            parent=parents[tag,h][at,i]
            np.testing.assert_allclose(r,data['y'][at,i,hz]/parent,atol=1e-12,rtol=1e-12,err_msg='horizon-specific L_J target contract')
            ratio=data['b'][at,i]/parent
            product=np.tanh((data['mhat'][at,hz]*data['uhat'][at,i,hz]-1)*ratio)
            covariance=np.tanh(data['chat'][at,i,hz]*ratio)
            direct=np.tanh((data['dhat'][at,i,hz]-1)*ratio)
            first={'O830':np.zeros(len(at)),'D830':direct,'P830':product,'C830':product,'S830':np.zeros(len(at))}[rule]
            second=covariance if rule in ('C830','S830') else np.zeros(len(at))
            expected=np.column_stack([data['z'][at,i],first,second])
            np.testing.assert_allclose(x,expected,atol=1e-12,rtol=1e-12,err_msg='horizon-specific B/L_J feature contract')
        for j in range(17):
            use=i==j
            if use.sum()<22:
                np.testing.assert_array_equal(beta[j],np.zeros(x.shape[1]))
                rows.append(dict(file=path.name,ticker=j,n=int(use.sum()),loss=0.,gap=0.,difference=0.))
                continue
            b=beta[j];value,g=objective(b,x[use],r[use]);gap=float(np.dot(g,b)+.5*max(abs(g)))
            assert sum(abs(b))<=.5+1e-10
            assert -1e-8<=gap<=1e-6*max(1.,abs(value)),(path.name,j,value,gap)
            other,ov,og=solve(x[use],r[use])
            difference=float(np.dot(other-b,other-b))
            assert difference<=(max(0,gap)+og)/11+1e-10
            assert abs(value-ov)<=max(gap,og,0)+1e-9
            rows.append(dict(file=path.name,ticker=j,n=int(use.sum()),loss=value,gap=gap,difference=difference))
        print(path.name,flush=True)
    pd.DataFrame(rows).to_csv(Path(__file__).with_name('training.csv'),index=False)
    primary=pd.read_csv(BASE.parent/'training.csv').set_index(['branch','block','h','rule','ticker'])
    for row in rows:
        branch,block,h,rule=Path(row['file']).stem.split('_')
        ref=primary.loc[(branch,block,int(h),rule,row['ticker'])]
        assert ref.n==row['n']
        np.testing.assert_allclose(row['loss'],ref.loss,atol=1e-9,rtol=1e-9)
        np.testing.assert_allclose(max(0,row['gap']),ref.gap,atol=1e-9,rtol=1e-9)
    Path(__file__).with_name('training_validation.json').write_text(json.dumps(dict(tasks=len(paths),personal=len(rows),passed=True))+'\n')


if __name__=='__main__':main()
