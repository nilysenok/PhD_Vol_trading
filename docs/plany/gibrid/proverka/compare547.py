from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'proverka/early_547'


def audit(name,keys):
    a,b=[pd.read_csv(d/f'{name}.csv').set_index(keys).sort_index() for d in (OUT,ROOT/'early_547')]
    assert a.index.is_unique and b.index.is_unique and set(a.columns)==set(b.columns)
    pd.testing.assert_index_equal(a.index,b.index)
    for col in a.columns:
        if name=='diagnostics' and col=='pg':
            mask=a.index.get_level_values('k')==5
            np.testing.assert_allclose(a.loc[mask,col],b.loc[mask,col],rtol=1e-12,atol=1e-14)
            assert (a.loc[~mask,col]<=1e-9).all() and (b.loc[~mask,col]<=1e-9).all()
            print('pgjoint max own/author',a.loc[~mask,col].max(),b.loc[~mask,col].max())
            continue
        if col in ('n','names','zeros','available','changed','up','down','high','rows','p5','p22','p63','active'):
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

    trust=audit('trust',['branch','h']); assert len(trust)==6
    key=['branch','block','h']
    previous=pd.read_csv(OUT.parent/'early_546/validation.csv').query('k==22').set_index(key)
    for k,g in d.groupby('k'):
        np.testing.assert_allclose(g[['control','v0','diagonal']],previous.loc[g.set_index(key).index,['control','v0','model']],rtol=1e-12,atol=1e-14)
    print('PASS 162 C/D/J controls retained')
    p=pd.read_csv(OUT/'solves.csv')
    print(len(p),p[['pg','pg_w','pg0']].max())
    r=pd.read_csv(OUT/'transfer.csv')
    print('eligible',r.matched.sum(),'accepted',r.accepted.sum())
    comp=pd.read_csv(OUT.parent/'early_545/validation.csv').query('k==22').set_index(key)
    personal=pd.read_csv(OUT/'decomposition.csv').set_index(['branch','h','rule']).personal
    d['win']=(d.model<d[['control','v0','diagonal']].min(axis=1))&(d.model<comp.loc[d.set_index(key).index,'model'].to_numpy())
    decisions=[]
    for (branch,h,k),q in d.groupby(['branch','h','k']):
        outer=q.block.str.len().eq(4)
        fraction=q.loc[~outer,'win'].mean()
        beat=q.loc[outer,'win'].item()
        person=personal[branch,h,'P'+str(k)]<personal[branch,h,'I']
        t=trust.set_index(['branch','h']).loc[(branch,h)]
        assert abs(t.local-d[(d.branch==branch)&(d.h==h)&(d.k==63)&d.block.str.len().eq(4)].model.item())<1.e-12
        viable=k!=63 or t.local<min(t.constant,t['count'])
        print(branch,h,k,fraction,beat,person,viable)
        decisions.append([branch,h,k,beat and fraction>=.75 and person and viable])
    print(pd.DataFrame(decisions).groupby([1,2])[3].all())
