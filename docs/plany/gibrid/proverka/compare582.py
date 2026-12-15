"""K585 independent early tests, with no reads of evaluation data."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'proverka/early_582';KEY=['branch','block','h','k']
COEFF=['cut','h','ticker','k','model']

def read(file):
    return pd.read_csv(file,float_precision='round_trip')

def criteria(table,diag,parts):
    ref=read(ROOT/'proverka/early_579/validation.csv').set_index(KEY).sort_index()
    v=table.set_index(KEY).sort_index();pd.testing.assert_index_equal(v.index,ref.index)
    ref2=read(ROOT/'proverka/early_581/validation.csv').set_index(KEY).sort_index()
    pd.testing.assert_index_equal(v.index,ref2.index)
    winners=v.model.lt(v.control)&v.model.lt(v.v0)&v.model.lt(v.diagonal)&v.model.lt(v.unbounded)&v.model.lt(ref.model)&v.model.lt(ref2.model)
    parts=parts.set_index(['branch','h','rule'])
    rows=[]
    for h in (1,5,22):
        for k in (5,22,63):
            rec=dict(h=h,k=k,passed=True)
            for branch,year,needed in [('full','2016',3),('T2019','2018',9)]:
                w=winners.xs((branch,h,k),level=['branch','h','k'])
                d=diag[(diag.branch==branch)&(diag.h==h)&(diag.k==k)]
                assert d.ticker.nunique()==len(d)==17
                q=int(w.loc[w.index.str.contains('Q')].sum())
                pers=parts.loc[(branch,h,f'P{k}'),'personal']<parts.loc[(branch,h,'I'),'personal']
                cnt=lambda c:int((d[c]>0).sum())
                rec.update({branch+'_'+name:val for name,val in dict(annual=w.loc[year],quarters=q,personal=pers,changed_v=cnt('changed_v'),changed_t=cnt('changed_t'),positive=cnt('sign')).items()})
                rec['passed']&=bool(w.loc[year] and q>=needed and pers and cnt("changed_v")>=9 and cnt("sign")>=9)
            both=(diag[diag.h.eq(h)].groupby(['branch','k']).sign.apply(lambda a:(a>0).sum()))
            assert len(both)==6
            rec['all_positive_gate']=bool((both>=9).all())
            rec['passed'] &= rec['all_positive_gate']
            if k==22 and rec['passed']:raise RuntimeError('primary passed, need explicit personal U')
            rows.append(rec)
    return pd.DataFrame(rows)

def own():
    output=criteria(*[read(OUT/(file+'.csv')) for file in ('validation','diagnostics','decomposition')])
    print(output.to_string(index=False),flush=True)
    file=ROOT/'proverka/ADMISSION_582.csv'
    if file.exists():pd.testing.assert_frame_equal(output,read(file))
    else:output.to_csv(file,index=False)
    return output

def compare(name,cols):
    a=read(OUT/f'{name}.csv').set_index(cols).sort_index()
    b=read(ROOT/f'early_582/{name}.csv').set_index(cols).sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    assert not set(b)-set(a)
    err=0
    for c in b:
        x=a[c].to_numpy();y=b[c].to_numpy()
        if pd.api.types.is_integer_dtype(y) or c=='sign':np.testing.assert_array_equal(x,y)
        else:
            np.testing.assert_allclose(x,y,rtol=1e-12,atol=1e-14)
            finite=np.isfinite(x)&np.isfinite(y)
            if finite.any():err=max(err,float(abs(x[finite]-y[finite]).max()))
    print('PASS',name,len(b),err,flush=True)

def coef(file):
    a=read(file)
    if file.parent!=OUT:a=pd.concat([a,read(OUT/"coef.csv")],ignore_index=True)
    b=read(ROOT/('early_582' if file.parent==OUT else 'deep_582')/'COEF.csv').set_index(COEFF).sort_index()
    assert b.index.is_unique
    cols=['prior','c','d']+[f'b{j}' for j in range(17)]
    assert not a.drop_duplicates(COEFF+cols).duplicated(COEFF).any()
    a=a.drop_duplicates(COEFF).set_index(COEFF).sort_index()
    assert not b.loc[~b.active].eligible.ge(22).any()
    b=b.loc[b.active];pd.testing.assert_index_equal(a.index,b.index)
    np.testing.assert_array_equal(a.n,b.n);np.testing.assert_array_equal(a.available,b.eligible)
    largest=0.;fail=[]
    for c in cols:
        x,y=a[c].to_numpy(),b[c].to_numpy()
        np.testing.assert_array_equal(np.isnan(x),np.isnan(y))
        for i in np.flatnonzero(abs(x-y)>1e-14+1e-12*abs(y)):
            fail.append(dict(zip(COEFF,a.index[i]),column=c,own=x[i],reported=y[i],delta=abs(x[i]-y[i]),limit=1e-14+1e-12*abs(y[i])))
        if np.isfinite(x).any():largest=max(largest,np.nanmax(abs(x-y)))
    print('COEF',len(a),b.index.get_level_values('cut').nunique(),'max component',largest,'strict exceedances',len(fail),'own max residual',a.residual.max(),flush=True)
    if fail:
        pd.DataFrame(fail).to_csv(file.parent/'COEF_EXCEED_582.csv',index=False,mode='x')
        raise AssertionError('component tolerance')
if __name__=='__main__':
    out=own()
    for name in ['validation','unbounded']:compare(name,KEY)
    compare('decomposition',['branch','h','rule'])
    compare('diagnostics',['branch','h','ticker','k'])
    val,diag,parts=[read(ROOT/'early_582'/(file+'.csv')) for file in ('validation','diagnostics','decomposition')]
    val=val.merge(read(ROOT/'early_582/unbounded.csv').rename(columns={'loss':'unbounded'}),on=KEY,validate='one_to_one')
    pd.testing.assert_frame_equal(out,criteria(val,diag,parts))
    print('PASS criteria',out.passed.sum(),'of',len(out),flush=True)
    coef(OUT/'coef.csv')
    compare('interaction',['year'])
    for f in ('bar_sources','coef','sources'):
        assert (OUT/(f+'.csv')).read_bytes()==(ROOT/'proverka/early_579'/(f+'.csv')).read_bytes()
    print('Independent fit and input digests coincide with previous audit')
