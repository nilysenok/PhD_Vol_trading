"""Independent comparison of registered K519 early tables."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent


def main():
    keys=['branch','block','h','k']
    own=pd.read_csv(OUT/'validation.csv').set_index(keys).sort_index();other=pd.read_csv(ROOT/'early_516/validation.csv').set_index(keys).sort_index()
    pd.testing.assert_index_equal(own.index,other.index)
    for c in ('n','zeros','names'):np.testing.assert_array_equal(own[c],other[c],err_msg=c)
    for c in ('base','control','model','delta'):np.testing.assert_allclose(own[c],other[c],rtol=1e-12,atol=1e-14,err_msg=c)
    print('PASS162early validation rows; exact n/zeros/names, M17 B/A/V/delta rtol1e-12 atol1e-14')
    print('max differences',abs(own[['base','control','model','delta']]-other[['base','control','model','delta']]).max().to_dict())
    keys=['branch','h','k']
    x=pd.read_csv(OUT/'diagnostics.csv').set_index(keys).sort_index();y=pd.read_csv(ROOT/'early_516/diagnostics.csv').set_index(keys).sort_index()
    pd.testing.assert_index_equal(x.index,y.index)
    for c in ('weight','gain','positive','negative','oracle'):np.testing.assert_allclose(x[c],y[c],rtol=1e-12,atol=1e-14,err_msg=c)
    assert x.negative.ge(0).all() and x.positive.ge(0).all() and x.oracle.ge(0).all()
    np.testing.assert_allclose(x.gain,x.positive-x.negative,rtol=1e-12,atol=1e-14)
    print('PASS18annual diagnostics; gains split into positive less nonnegative cost')
    rows=[];table=own.reset_index()
    for h in (1,5,22):
        for k in (5,22,63):
            q=table.loc[table.h.eq(h)&table.k.eq(k)];row=dict(h=h,k=k)
            for branch,year in [('full','2016'),('T2019','2018')]:
                z=q[q.branch.eq(branch)];inner=z.loc[z.block.str.contains('Q'),'delta']
                row[branch+'_validation_delta']=z.loc[z.block.eq(year),'delta'].iloc[0]
                row[branch+'_improved_quarters']=int(inner.lt(0).sum());row[branch+'_quarters']=len(inner)
            row['passes_20']=bool(row['full_validation_delta']<0 and row['T2019_validation_delta']<0 and row['full_improved_quarters']>row['full_quarters']/2 and row['T2019_improved_quarters']>row['T2019_quarters']/2)
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'CRITERIA.csv',index=False)
    print('Registered criterion20:',sum(x['passes_20'] for x in rows),'of9 passed')


if __name__=='__main__':main()
