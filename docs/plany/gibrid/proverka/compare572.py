from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).parent
keys=['branch','block','h','k']
prefix=['branch','h','k']
coef_key=['cut','h','ticker','b','k']
def read(p,k):
    return pd.read_csv(p,float_precision='round_trip').set_index(k,verify_integrity=True).sort_index()

def check(a,b):
    pd.testing.assert_index_equal(a.index,b.index)
    m=0
    for col in b:
        x=a[col].to_numpy(dtype=float);y=b[col].to_numpy(dtype=float)
        exact=col in {'n','names','zeros','eligible','available','changed','changed_v','changed_t','better_t','active','s_count','k_count','n_count'}
        ok=(x==y)|(np.isnan(x)&np.isnan(y)) if exact else np.isclose(x,y,rtol=1e-12,atol=1e-14,equal_nan=True)
        if not ok.all():print(col,(~ok).sum(),pd.concat([a[col][~ok],b[col][~ok]],axis=1).head())
        assert ok.all(),col
        finite=np.isfinite(x)&np.isfinite(y)
        if finite.any():m=max(m,float(abs(x[finite]-y[finite]).max()))
    print('MATCH rows',len(a),'max abs',m)
def run():
    tables={}
    for f,k in [('validation',keys),('unbounded',keys),('calibration',keys),('decomposition',['branch','h','rule']),('diagnostics',prefix+['ticker']),('COEF',coef_key)]:
        print(f)
        a=read(root/'early_572'/f'{f.lower()}.csv',k)
        b=read(root.parent/'early_572'/f'{f}.csv',k)
        check(a,b);tables[f]=a
    v=tables['validation'].copy()
    prior=read(root/'early_571/validation.csv',keys)
    check(v,prior[['n','names','base','control','v0','zeros']])
    v['previous']=prior.model
    v['ok']=(v.model<v[['previous','control','v0','diagonal','unbounded']].min(axis=1))
    v=v.reset_index()
    outside=v.block.str.len().eq(4)
    z=v[outside].set_index(prefix).copy()
    z['quarters']=v[~outside].groupby(prefix).ok.sum()
    d=tables['diagnostics']
    z['better']=d.better_t.groupby(level=prefix).sum()
    z['changed']=d.changed_v.gt(0).groupby(level=prefix).sum()
    dec=tables['decomposition']
    z['personal']=[dec.loc[(b,h,'P'+str(k)),'personal']<dec.loc[(b,h,'I'),'personal'] for b,h,k in z.index]
    cal=tables['calibration'].reset_index()
    out=cal[cal.block.str.len().eq(4)].set_index(prefix)
    z['brier']=out.brier;z['brier_t']=out.brier_t
    z['more']=[a.brier<a.brier_t if k!=63 else a.model<z.loc[(b,h,5),'model'] for (b,h,k),a in z.iterrows()]
    z['pass']=z.ok&z.quarters.ge([3 if b=='full' else 9 for b,h,k in z.index])&z.personal&z.better.ge(9)&z.changed.ge(9)&z.more
    print(z[['model','diagonal','unbounded','ok','quarters','better','changed','personal','brier','brier_t','more','pass']].to_string())
    print('accepted',z['pass'].groupby(level=['h','k']).all().sum())
    target=root/'ADMISSION_572.csv'
    if target.exists():pd.testing.assert_frame_equal(z,pd.read_csv(target,index_col=prefix))
    else:z.to_csv(target)
    print(out[['n','s_count','k_count','n_count']].query('k==5'))
if __name__=='__main__':run()
