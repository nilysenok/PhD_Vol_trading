"""Registered technical K537 contrast against the retained diagnostic K535."""
from pathlib import Path
import pandas as pd
import numpy as np
from krug534 import DATA,loss,compact519
ROOT=Path(__file__).resolve().parents[1]
rows=[];papers=[]
for period,source in [('full','full'),('T2019','T2019'),('full_bez2022','full'),('extended','extended')]:
    for h in (1,5,22):
        for k in (5,22,63):
            own=f'H534_P{k}';old=f'H532_P{k}'
            a=compact519.read(DATA/f'krug_534/{own}_{source}_h{h}.parquet')
            b=compact519.read(DATA/f'krug_532/{old}_{source}_h{h}.parquet')
            pd.testing.assert_frame_equal(a[['ticker','date','tp','rv']],b[['ticker','date','tp','rv']],check_exact=True)
            if period=='full_bez2022':
                take=a.date.dt.year.ne(2022)
                a=a.loc[take];b=b.loc[take]
            difference=a[own].to_numpy()-b[old].to_numpy()
            changed=abs(difference)>1e-12
            gain=loss(a.rv.to_numpy(),a[own].to_numpy())-loss(b.rv.to_numpy(),b[old].to_numpy())
            bypaper=pd.Series(gain,index=a.ticker).groupby(level=0).mean()
            assert len(bypaper)==17
            first=a.loc[changed,'date'].min()
            rows.append(dict(period=period,h=h,k=k,n=len(a),changed=int(changed.sum()),first=first,maximum=float(abs(difference).max()),dq=float(bypaper.mean())))
            papers.extend(dict(period=period,h=h,k=k,ticker=ticker,n=int(a.ticker.eq(ticker).sum()),dq=value) for ticker,value in bypaper.items())
expected=pd.DataFrame(rows).set_index(['period','h','k']).sort_index()
record=pd.read_csv(ROOT/'deep_534/CALENDAR.csv',parse_dates=['first'],float_precision='round_trip').set_index(['period','h','k']).sort_index()
pd.testing.assert_index_equal(expected.index,record.index)
for col in ('n','changed','first'):pd.testing.assert_series_equal(expected[col],record[col],check_exact=True)
np.testing.assert_allclose(expected[['maximum','dq']],record[['maximum','dq']],rtol=1e-12,atol=1e-14)
pd.DataFrame(rows).to_csv(ROOT/'proverka/CALENDAR_534.csv',index=False)
pd.DataFrame(papers).to_csv(ROOT/'proverka/CALENDAR_PAPERS_534.csv',index=False)
keys=['period','h','k','ticker']
p=pd.DataFrame(papers).set_index(keys)
g=[]
for n in (532,534):
    x=pd.read_csv(ROOT/f'deep_{n}/GROUPS.csv',dtype={'key':str},float_precision='round_trip')
    x=x.loc[x.axis.eq('ticker')].rename(columns={'key':'ticker'})
    x['k']=x.rule.str.extract(r'_P(\d+)$').astype(int)
    g.append(x.set_index(keys).dq)
key=p.index.intersection(g[0].index).intersection(g[1].index)
assert len(key)==306
np.testing.assert_allclose(p.loc[key,'dq']/17,g[1].loc[key]-g[0].loc[key],rtol=1e-12,atol=1e-14)
print('PASS CALENDAR 36 contrasts, all exact n/changed/first, 612 per-paper QLIKE contrasts; 306 matched DEEP contributions')
print(expected[['changed','first','maximum','dq']].to_string())
