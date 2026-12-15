"""Independent K564 early comparison; no evaluation period reads."""
import numpy as np
import pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'proverka/early_561';KEY=['branch','block','h','k']
def compare(name,keys,rename=None,include_sums=False):
    own=pd.read_csv(O/f'{name}.csv').rename(columns=rename or {}).set_index(keys).sort_index()
    other=pd.read_csv(R/f'early_561/{name}.csv').set_index(keys).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);maximum=0.
    for col in other:
        if col not in own or name=='diagnostics' and col in ('down','up') and not include_sums:continue
        a,b=own[col].to_numpy(),other[col].to_numpy()
        if pd.api.types.is_numeric_dtype(other[col]):
            np.testing.assert_array_equal(np.isnan(a),np.isnan(b));ok=np.isfinite(b)
            if pd.api.types.is_integer_dtype(other[col]):np.testing.assert_array_equal(a,b)
            np.testing.assert_allclose(a[ok],b[ok],rtol=1e-12,atol=1e-14)
            if ok.any():maximum=max(maximum,float(np.max(abs(a[ok]-b[ok]))))
    print('PASS',name,len(own),'max',maximum,flush=True)

def main():
    for name in ['validation','unbounded']:compare(name,KEY)
    compare('decomposition',['branch','h','rule'])
    compare('diagnostics',['branch','h','ticker','k'],{'active':'available','available':'eligible','changed':'changed_v','changed_i':'changed','floor_P':'floor_p','floor_V':'floor_v','floor_T':'floor_t'})
    keys=['cut','h','ticker','k','model'];a=pd.read_csv(O/'coef.csv')
    for _,q in a.groupby(keys):
        for col in ['c','d']+[c for c in a if c.startswith('b') and c[1:].isdigit()]:
            x=q[col].dropna().to_numpy()
            if len(x):np.testing.assert_array_equal(x,np.full(len(x),x[0]))
    a=a.drop_duplicates(keys).set_index(keys).sort_index()
    b=pd.read_csv(R/'early_561/COEF.csv').set_index(keys).sort_index()
    missing=b.loc[b.index.difference(a.index)]
    assert len(missing)==3 and missing.active.eq(False).all() and missing.eligible.lt(22).all()
    b=b.loc[b.active];pd.testing.assert_index_equal(a.index,b.index)
    maximum=0.;fail=[]
    for col in ['c','d']+[c for c in b if c.startswith('b') and c[1:].isdigit()]:
        x,y=a[col].to_numpy(),b[col].to_numpy();np.testing.assert_array_equal(np.isnan(x),np.isnan(y));ok=np.isfinite(y)

        for ix in np.flatnonzero(ok & (abs(x-y)>1e-14+1e-12*abs(y))):fail.append(dict(zip(keys,a.index[ix]),column=col,own=x[ix],reported=y[ix],delta=abs(x[ix]-y[ix]),limit=1e-14+1e-12*abs(y[ix])))
        if ok.any():maximum=max(maximum,float(np.max(abs(x[ok]-y[ok]))))
    np.testing.assert_array_equal(a.available,b.eligible)
    pd.DataFrame(fail).to_csv(R/'proverka/COEF_EXCEED_561.csv',index=False)
    print('COEF',len(a),'max',maximum,'strict exceedances',len(fail),flush=True)
    table=pd.read_csv(O/'validation.csv').set_index(KEY);old=pd.read_csv(R/'proverka/early_560/validation.csv').set_index(KEY)
    parts=pd.read_csv(O/'decomposition.csv').set_index(['branch','h','rule']);diag=pd.read_csv(O/'diagnostics.csv');records=[]
    for h in [1,5,22]:
        for k in [5,22,63]:
            rec=dict(h=h,k=k);passed=True
            for branch,year,need in [('full','2016',3),('T2019','2018',9)]:
                q=table.xs((branch,h,k),level=['branch','h','k']);ref=old.xs((branch,h,k),level=['branch','h','k'])
                win=q.model.lt(q.control)&q.model.lt(q.v0)&q.model.lt(q.diagonal)&q.model.lt(q.unbounded)&q.model.lt(ref.model)
                annual=bool(win.loc[year]);quarters=int(win.loc[win.index.str.contains('Q')].sum());personal=bool(parts.loc[(branch,h,f'P{k}'),'personal']<parts.loc[(branch,h,'I'),'personal'])
                d=diag[diag.branch.eq(branch)&diag.h.eq(h)&diag.k.eq(k)];changed=int(d.changed.gt(0).sum());signs=int((d.beta.lt(0) if k==5 else d.beta.gt(0)).sum())
                rec.update({branch+'_annual':annual,branch+'_quarters':quarters,branch+'_personal':personal,branch+'_changed_names':changed,branch+'_signs':signs})
                passed &= annual and quarters>=need and personal and changed>=9 and signs>=9
            rec['passed']=passed;records.append(rec)
    out=pd.DataFrame(records);out.to_csv(R/'proverka/ADMISSION_561.csv',index=False)
    assert not out.passed.any();print('PASS independent criteria admission0/9; down/up sums excluded here, retained separate FAIL audit',flush=True)
if __name__=='__main__':main()
