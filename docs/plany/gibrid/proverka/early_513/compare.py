"""Registered early K516/K516A validation, exact counters and strict tolerances."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent


def main():
    keys=['branch','block','h','k']
    own=pd.read_csv(OUT/'validation.csv').set_index(keys).sort_index()
    other=pd.read_csv(ROOT/'early_513/validation.csv').set_index(keys).sort_index()
    pd.testing.assert_index_equal(own.index,other.index)
    for c in ('n','zeros'):np.testing.assert_array_equal(own[c],other[c],err_msg=c)
    for c in ('base','model','delta'):np.testing.assert_allclose(own[c],other[c],rtol=1e-12,atol=1e-14,err_msg=c)
    coverage=pd.read_csv(OUT/'COVERAGE.csv').set_index(keys).sort_index()
    np.testing.assert_array_equal(coverage.papers,other.names)
    print('PASS162early rows; n/zeros/names exact; base/model/delta rtol1e-12 atol1e-14')
    print('max differences',abs(own[['base','model','delta']]-other[['base','model','delta']]).max().to_dict())
    print('papers',coverage.papers.min(),coverage.papers.max())
    flags=[]
    table=own.reset_index()
    for h in (1,5,22):
        for k in (5,22,63):
            q=table.loc[table.h.eq(h)&table.k.eq(k)];row=dict(h=h,k=k)
            for branch,year in [('full','2016'),('T2019','2018')]:
                x=q[q.branch.eq(branch)];inner=x.loc[x.block.str.contains('Q'),'delta']
                row[branch+'_validation_delta']=x.loc[x.block.eq(year),'delta'].iloc[0]
                row[branch+'_improved_quarters']=int(inner.lt(0).sum());row[branch+'_quarters']=len(inner)
            row['passes_20']=bool(row['full_validation_delta']<0 and row['T2019_validation_delta']<0 and row['full_improved_quarters']>row['full_quarters']/2 and row['T2019_improved_quarters']>row['T2019_quarters']/2)
            flags.append(row)
    pd.DataFrame(flags).to_csv(OUT/'CRITERIA.csv',index=False)
    print('Registered criterion20:',sum(x['passes_20'] for x in flags),'of9 passed')


if __name__=='__main__':main()
