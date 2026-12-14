from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'proverka/early_544'


def audit(name,keys):
    a,b=[pd.read_csv(d/f'{name}.csv').set_index(keys).sort_index() for d in (OUT,ROOT/'early_544')]
    assert a.index.is_unique and b.index.is_unique and set(a.columns)==set(b.columns)
    pd.testing.assert_index_equal(a.index,b.index)
    for col in a.columns:
        if col in ('n','names','zeros','available','changed','up','down','high','rows','p5','p22','p63','days','episodes','valid','flat','returned','pairs','events','better'):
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

    a=d.set_index(['branch','block','h','k'])
    b=pd.read_csv(ROOT/'proverka/early_543/validation.csv').set_index(['branch','block','h','k']).sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    np.testing.assert_array_equal(a[['control','diagonal']],b[['control','diagonal']])
    print('PASS 162 C,D against independent K546')
    keys=['branch','h','k']
    t=audit('transfer',keys).set_index(keys)
    assert len(t)==18
    dz=pd.read_csv(OUT/'increments.csv').groupby(keys)
    count=dz.changed.sum()
    np.testing.assert_array_equal(t.better,dz['diff'].apply(lambda x:int((x<0).sum())))
    np.testing.assert_allclose(t.own-t.other,dz['diff'].mean(),atol=1e-14)
    parts=pd.read_csv(OUT/'decomposition.csv').set_index(['branch','h','rule'])
    support=[]
    for (branch,h,k),group in d.groupby(keys):
        annual=group.block.isin(['2016','2018'])
        z=group.set_index('block')
        prior=b.loc[(branch,slice(None),h,63),'model'].to_numpy()
        compare=group.model.to_numpy()<np.minimum(np.minimum(group.control,group.diagonal),prior)
        wins=int(compare[~annual].sum())
        annual_win=bool(compare[annual].item())
        x=t.loc[branch,h,k];n=count.loc[branch,h,k]
        transfer=(x.own<x.other and x.personal<min(x.other_personal,parts.loc[(branch,h,'I')].personal) and x.better*2>=n and x.better>=2)
        print(branch,h,k,'external',annual_win,'quarters',wins,len(group)-1,'placebo',transfer,'strict wins',x.better,'of',n)
        if transfer and annual_win and 4*wins>=3*(len(group)-1):support.append((h,k))
    print('p20 accepted',set(x for x in support if support.count(x)==2))
