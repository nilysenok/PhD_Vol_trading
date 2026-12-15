"""Independent early K563 bindings; only early aggregate exports are read."""
from pathlib import Path
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parents[1]
OUT=R/'proverka/early_560'
KEY=['branch','block','h','k']


def compare(name,keys,reported=None):
    a=pd.read_csv(OUT/f'{name}.csv').set_index(keys)
    b=pd.read_csv(R/f'early_560/{reported or name}.csv').set_index(keys)
    assert a.index.equals(b.index),(name,'keys')
    maximum=0.
    for col in b:
        if col not in a:continue
        x,y=a[col].to_numpy(),b[col].to_numpy()
        if pd.api.types.is_numeric_dtype(b[col]):
            if pd.api.types.is_integer_dtype(b[col]):
                np.testing.assert_array_equal(x,y)
            np.testing.assert_array_equal(np.isnan(x),np.isnan(y))
            valid=np.isfinite(y)
            np.testing.assert_allclose(x[valid],y[valid],rtol=1e-12,atol=1e-14)
            if valid.any():maximum=max(maximum,float(np.max(abs(x[valid]-y[valid]))))
    print('PASS',name,len(a),'max',maximum)


def main():
    compare('validation',KEY)
    compare('unbounded',KEY)
    compare('extra',KEY)
    compare('decomposition',['branch','h','rule'])
    compare('diagnostics',['branch','h','ticker','k'])
    compare('severity',['branch','h','ticker','k'])
    own=pd.read_csv(OUT/'coef.csv');own['model']=own.model.replace({'m':'M','r':'R'})
    keys=['cut','h','ticker','k','model']
    for _,q in own.groupby(keys):
        for col in [c for c in own if c.startswith('b') and c[1:].isdigit()]+['c','d','q','a0']:
            x=q[col].dropna().to_numpy()
            if len(x):np.testing.assert_array_equal(x,np.full(len(x),x[0]))
    own=own.drop_duplicates(keys).set_index(keys).sort_index()
    reported=pd.read_csv(R/'early_560/COEF.csv').set_index(keys).sort_index()
    assert own.index.equals(reported.index) and len(own)==7293
    maximum=0.
    for col in ['c','d','q']+[f'b{j}' for j in range(10)]:
        x,y=own[col].to_numpy(),reported[col].to_numpy();np.testing.assert_array_equal(np.isnan(x),np.isnan(y))
        valid=np.isfinite(y);np.testing.assert_allclose(x[valid],y[valid],rtol=1e-12,atol=1e-14)
        maximum=max(maximum,float(np.max(abs(x[valid]-y[valid]))))
    print('PASS7293 coefficients; prefix-identical duplicates; max',maximum)
    table=pd.read_csv(OUT/'validation.csv').set_index(KEY)
    old=pd.read_csv(R/'proverka/early_559/validation.csv').set_index(KEY)
    extra=pd.read_csv(OUT/'extra.csv').set_index(KEY)
    parts=pd.read_csv(OUT/'decomposition.csv').set_index(['branch','h','rule'])
    diag=pd.read_csv(OUT/'diagnostics.csv')
    severity=pd.read_csv(OUT/'severity.csv')
    records=[]
    for h in [1,5,22]:
        for k in [5,22,63]:
            passed=True;rec=dict(h=h,k=k)
            for branch,year,need in [('full','2016',3),('T2019','2018',9)]:
                q=table.xs((branch,h,k),level=['branch','h','k']);ref=old.xs((branch,h,k),level=['branch','h','k'])
                ok=q.model.lt(q.control)&q.model.lt(q.v0)&q.model.lt(q.diagonal)&q.model.lt(q.unbounded)&q.model.lt(ref.model)
                if k!=5:ok &= q.model.lt(extra.xs((branch,h,k),level=['branch','h','k']).loss)
                annual=bool(ok.loc[year]);quarters=int(ok.loc[ok.index.str.contains('Q')].sum())
                personal=parts.loc[(branch,h,f'P{k}'),'personal']<parts.loc[(branch,h,'I'),'personal']
                d=diag[diag.branch.eq(branch)&diag.h.eq(h)&diag.k.eq(k)]
                changed=int(d.changed.gt(0).sum())
                s=severity[severity.branch.eq(branch)&severity.h.eq(h)&severity.k.eq(k)]
                size=bool(len(s)==17 and s.hits.gt(0).all() and s.size_p.mean()<s.size0.mean() and s.size_p.mean()<s.size_v.mean())
                tail=bool(s.brier.mean()<s.brier0.mean()) if k==63 else True
                branch_ok=annual and quarters>=need and personal and changed>=9 and size and tail
                passed &= branch_ok
                rec.update({branch+'_annual':annual,branch+'_quarters':quarters,branch+'_personal':personal,branch+'_changed_names':changed,branch+'_size':size,branch+'_tail':tail})
            rec['passed']=passed;records.append(rec)
    result=pd.DataFrame(records);result.to_csv(R/'proverka/ADMISSION_560.csv',index=False)
    assert not result.passed.any()
    print('PASS independent admission0/9; all predicates saved ADMISSION_560.csv')


if __name__=='__main__':main()
