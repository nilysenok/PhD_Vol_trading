from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'proverka/early_540'


def audit(name,keys):
    a,b=[pd.read_csv(d/f'{name}.csv').set_index(keys).sort_index() for d in (OUT,ROOT/'early_540')]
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
    t=audit('support',keys).set_index(keys)
    reg=pd.read_csv(ROOT/'early_540/registry.csv').set_index(keys).sort_index()
    pd.testing.assert_index_equal(t.index,reg.index)
    np.testing.assert_allclose(t.loss_s,reg.loss_s,rtol=1e-12,atol=1e-14)
    assert reg.full.eq(0).all() and reg.test2019.eq(0).all() and (reg.attempt.to_numpy()==(t.index.get_level_values('k')!=5)).all()
    assert reg.reset_index().branch.map(dict(full='val2016',T2019='val2018')).eq(reg.period.to_numpy()).all()
    assert len(t)==18
    assert reg.attempt.sum()==12
    print('PASS 12 independent S controls and 6 repeated P5')
    old=ROOT/'proverka/early_539'
    prior=pd.read_csv(old/'transitions.csv').set_index(keys).sort_index()
    for col in ['n','events','dates','q','brier0']:
        np.testing.assert_array_equal(prior[col],t[col])
    allkeys=keys+['block']
    hist=pd.read_csv(old/'validation.csv')
    d=d.merge(hist,on=allkeys,validate='1:1',suffixes=['','_old'])
    assert len(d)==162
    for col in ['n','names','zeros','base','control','diagonal']:
        np.testing.assert_allclose(d[col],d[col+'_old'],atol=1e-14,rtol=1e-12)
    qualified=[]
    for (branch,h,k),group in d.groupby(keys):
        external=group.block.isin(['2016','2018'])
        mask=group.model<group[['control','diagonal','model_old']].min(axis=1)
        n=int((~external).sum())
        assert n==(4 if branch=='full' else 12)
        wins=int(mask[~external].sum())
        row=t.loc[branch,h,k];prev=prior.loc[branch,h,k]
        brier=row.brier<min(row.brier0,prev.brier,prev.brier_dir)
        m=group[external].model.item()
        if k==5:
            np.testing.assert_allclose([row.p,row.brier,m],[row.s,row.brier_s,row.loss_s],atol=1e-14)
            support=True
        else:support=row.brier<row.brier_s and m<row.loss_s
        print(branch,h,k,'external',mask[external].item(),'quarters',wins,n,'brier',brier,'support',support)
        if mask[external].item() and wins*2>n and brier and support:qualified.append((h,k))
    print('p20 accepted',set(x for x in qualified if qualified.count(x)==2))
