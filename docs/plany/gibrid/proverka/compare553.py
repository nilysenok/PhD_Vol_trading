from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'proverka/early_553'


def audit(name,keys):
    a,b=[pd.read_csv(d/f'{name}.csv').set_index(keys).sort_index() for d in (OUT,ROOT/'early_553')]
    if name=='validation':
        u=pd.read_csv(ROOT/'early_553/unbounded.csv').set_index(keys)
        assert len(u)==162 and u.index.is_unique
        pd.testing.assert_index_equal(b.index,u.sort_index().index)
        b=b.join(u.rename(columns={'loss':'unbounded'}),validate='one_to_one')
    assert a.index.is_unique and b.index.is_unique and set(a.columns)==set(b.columns)
    pd.testing.assert_index_equal(a.index,b.index)
    for col in a.columns:
        if col in ('n','names','zeros','available','changed','n_a','n_s','grid','unstable','active','other','n_pre','n_post','short','day','up','down','high','rows','p5','p22','p63'):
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

    phase=audit('phase',['branch','h'])
    assert len(phase)==6
    current=d.set_index(['branch','block','h','k']).sort_index()
    previous=pd.read_csv(ROOT/'proverka/early_549/validation.csv').set_index(['branch','block','h','k']).reindex(current.index)
    np.testing.assert_allclose(current[['control','v0','diagonal']],previous[['control','v0','diagonal']],rtol=1e-12,atol=1e-14)
    print('PASS162D/J/U controls retain independent549 within unchanged numerical tolerance')

    p=phase.set_index(['branch','h'])
    early=z[z.h.eq(22)&z.k.eq(63)]
    first=early[early.branch.eq('full')]
    assert p.loc[('full',22),'active']==0
    assert ((first.n_pre<22)|(first.n_post<22)).all()
    print('2016h22 support n_pre',first.n_pre.min(),first.n_pre.max(),'n_post',first.n_post.min(),first.n_post.max(),'available',first.available.sum(),'grid',first.grid.sum())
    print('h22regret full/T2019',p.loc[('full',22),'regret'],p.loc[('T2019',22),'regret'])
