from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'proverka/early_539'


def audit(name,keys):
    a,b=[pd.read_csv(d/f'{name}.csv').set_index(keys).sort_index() for d in (OUT,ROOT/'early_539')]
    assert a.index.is_unique and b.index.is_unique and set(a.columns)==set(b.columns)
    pd.testing.assert_index_equal(a.index,b.index)
    for col in a.columns:
        if col in ('n','names','zeros','available','changed','up','down','high','rows','p5','p22','p63','events','alerts','dates','false'):
            np.testing.assert_array_equal(a[col],b[col],err_msg=col)
        else:
            print(name,col,'max',abs(a[col]-b[col]).max())
            np.testing.assert_allclose(a[col],b[col],rtol=1e-12,atol=1e-14)
    print('PASS',len(a),name)
    return a.reset_index()


if __name__=='__main__':
    d=audit('validation',['branch','block','h','k'])
    z=audit('diagnostics',['branch','h','ticker','k'])
    assert len(d)==162 and len(z)==306
    assert len(audit('decomposition',['branch','h','rule']))==30
    keys=['branch','h','k']
    t=audit('transitions',keys).set_index(keys)
    reg=pd.read_csv(ROOT/'early_539/registry.csv').set_index(keys).sort_index()
    pd.testing.assert_index_equal(t.index,reg.index)
    np.testing.assert_allclose(t.loss_dir,reg.loss_dir,rtol=1e-12,atol=1e-14)
    assert reg.full.eq(0).all() and reg.test2019.eq(0).all() and reg.attempt.eq(1).all()
    assert reg.reset_index().branch.map(dict(full='val2016',T2019='val2018')).eq(reg.period.to_numpy()).all()
    assert len(t)==18
    print('PASS 18 independent direct controls')
    qualified=[]
    for (branch,h,k),group in d.groupby(['branch','h','k']):
        outer=group.block.isin(['2016','2018'])
        internal=group[~outer]
        good=int((internal.model<internal[['control','diagonal']].min(axis=1)).sum())
        assert len(internal)==(4 if branch=='full' else 12)
        print(branch,h,k,'external',bool((group.model<group[['control','diagonal']].min(axis=1))[outer].item()),'quarters',good,len(internal))

        stat=t.loc[branch,h,k]
        accept=bool((group.model<group[['control','diagonal']].min(axis=1))[outer].item() and good>len(internal)/2 and stat.brier<min(stat.brier0,stat.brier_dir))
        if accept:qualified.append((h,k))
    print('p20 accepted',set(x for x in qualified if qualified.count(x)==2))
