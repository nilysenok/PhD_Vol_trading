"""Independent exact-degeneracy audit of a published DEEP triple."""
import sys
import numpy as np
import pandas as pd
import deep_round_audit as a


def audit(last):
    assert last%3==2
    rows=[];saved=pd.read_csv(a.DOC/f'deep_{last}/JOINT.csv').set_index(['k','period','h'])
    for period in ('full','T2019'):
        for h in (1,5,22):
            p=a.baseline(period,h)
            for k in (5,22,63):
                numbers=(last-2,last-1,last)
                changes=np.column_stack([a.contributions(p,a.forecast(n,k,period,h))[0][:,1] for n in numbers])
                daily=pd.DataFrame(changes).groupby(p.date.reset_index(drop=True)).sum().to_numpy()
                var=np.var(daily,axis=0);constant=(daily==daily[0]).all(axis=0)
                for i,n in enumerate(numbers):
                    rows.append(dict(period=period,h=h,k=k,round=n,variance=var[i],constant=constant[i],max_daily=float(abs(daily[:,i]).max()),max_row=float(abs(changes[:,i]).max())))
                for (i,j),name in [((0,1),'c12'),((0,2),'c13'),((1,2),'c23')]:
                    assert np.isnan(saved.loc[(k,period,h),name])==bool(constant[i] or constant[j]),(k,period,h,name,var)
    table=pd.DataFrame(rows);table.to_csv(a.DOC/f'proverka/JOINT_VARIANCE_{last}.csv',index=False)
    print('PASS all54 member variances; every undefined correlation iff a member is exactly constant')
    print(table.loc[table.h.eq(22)].to_string(index=False))


if __name__=='__main__':
    for n in map(int,sys.argv[1:]):audit(n)
