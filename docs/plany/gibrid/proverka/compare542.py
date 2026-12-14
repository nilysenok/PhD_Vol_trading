from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'proverka/early_542'


def audit(name,keys):
    a,b=[pd.read_csv(d/f'{name}.csv').set_index(keys).sort_index() for d in (OUT,ROOT/'early_542')]
    assert a.index.is_unique and b.index.is_unique and set(a.columns)==set(b.columns)
    pd.testing.assert_index_equal(a.index,b.index)
    for col in a.columns:
        if col in ('n','names','zeros','available','changed','up','down','high','rows','p5','p22','p63'):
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
    part=audit('decomposition',['branch','h','rule']).set_index(['branch','h','rule'])
    assert len(part)==30
    sup=audit('support',['branch','ticker'])
    assert len(sup)==34
    print(sup.groupby('branch').sum(numeric_only=True))
    qualified=[]
    for (branch,h,k),group in d.groupby(['branch','h','k']):
        outer=group.block.isin(['2016','2018'])
        internal=group[~outer]
        diff=group.model-group[['control','diagonal']].min(axis=1)
        good=int((diff[~outer]<0).sum())
        assert len(internal)==(4 if branch=='full' else 12)
        external=diff[outer].item()<0
        residual=part.loc[(branch,h,'P'+str(k)),'personal']-min(part.loc[(branch,h,r),'personal'] for r in ['C','I'])
        print(branch,h,k,'external',external,'quarters',good,len(internal),'personal',residual,'delta',diff[outer].item(),'closest',abs(diff).min())
        if external and good*4>=len(internal)*3 and residual<0:qualified.append((h,k))
    print('p20 accepted',set(x for x in qualified if qualified.count(x)==2))
