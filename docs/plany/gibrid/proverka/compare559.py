import pandas as pd,numpy as np
from pathlib import Path
import krug559 as m
root=Path(__file__).resolve().parents[1]
src=root/'early_559';dst=root/'proverka/early_559'
key=['cut','h','ticker','k','model']
def read(p):return pd.read_csv(p,float_precision='round_trip')
def table(f,keys):return f.set_index(keys,verify_integrity=True).sort_index()
def compare(name,keys,a,b,extra=False):
    a=table(a,keys);b=table(b,keys)
    pd.testing.assert_index_equal(a.index,b.index)
    assert set(a.columns)==set(b.columns),(name,a.columns,b.columns)
    worst=0.;failed=[]
    for col in a.columns:
        if col=='active' or a[col].dtype.kind in 'biu':
            unequal=a[col]!=b[col]
        else:
            d=abs(a[col]-b[col]);worst=max(worst,d.max())
            unequal=~np.isclose(a[col],b[col],rtol=1.e-12,atol=1.e-14,equal_nan=True)
        for i in np.flatnonzero(unequal):
            failed.append(dict(zip(keys,a.index[i]),field=col,own=a.iloc[i][col],reported=b.iloc[i][col]))
    if failed:
        pd.DataFrame(failed).to_csv(dst/f'excess_{name}.csv',index=False)
        print('FAIL',name,len(failed),'outside tolerance',failed[:2])
    else:print('PASS',name,len(a),'max',worst)
    return not failed

def check_coef(own,original,label):
    a=own.drop_duplicates()
    print('max reported residual',original.residual.max(),'own',a.residual.max())
    print('Unique fits',len(a),a.active.sum())
    z=table(a,key);x=table(original,key)
    print('Maximum beta gap',(z.filter(regex='^b')-x.filter(regex='^b')).abs().max().max())
    return compare(label,key,a.drop(columns='residual'),original.drop(columns='residual'))

def main():
    keyv=['branch','block','h','k']
    checks=[]
    for name in ['diagnostics','decomposition','run','probability','bins']:
        coords={'diagnostics':['branch','h','ticker','k'],'decomposition':['branch','h','rule'],'run':keyv,'probability':['branch','h','k','ticker'],'bins':['branch','h','k','bin']}[name]
        checks.append(compare(name,coords,read(dst/f'{name}.csv'),read(src/f'{name}.csv')))
    v=read(src/'validation.csv').merge(read(src/'unbounded.csv').rename(columns={'loss':'unbounded'}),on=keyv,validate='one_to_one')
    checks.append(compare('validation',keyv,read(dst/'validation.csv'),v))
    checks.append(check_coef(read(dst/'coef.csv'),read(src/'COEF.csv'),'coef'))
    assert all(checks)

if __name__=='__main__':main()

if __name__=='__main__':
    k=['branch','block','h','k']
    a=table(read(dst/'validation.csv'),k)
    b=table(read(src/'validation.csv').merge(read(src/'unbounded.csv').rename(columns={'loss':'unbounded'}),on=k),k)
    prev=table(read(root/'early_558/validation.csv'),k)
    for frame,path in [(a,dst),(b,src)]:
        frame['prior']=prev.model
        frame['duration']=table(read(path/'run.csv'),k).loss
    for target in ['duration','prior','diagonal','v0','control','unbounded']:
        np.testing.assert_array_equal(a.model<a[target],b.model<b[target])
    s=['branch','h','k']
    left=read(dst/'probability.csv').groupby(s)[['brier_p','brier_v','brier_q']].mean()
    right=read(src/'probability.csv').groupby(s)[['brier_p','brier_v','brier_q']].mean()
    for col in ['brier_q','brier_v']:
        np.testing.assert_array_equal(left.brier_p<left[col],right.brier_p<right[col])
    assert (left.brier_p>left.brier_q).all()
    print('PASS strict pair signs for all six loss controls and both Brier controls')
