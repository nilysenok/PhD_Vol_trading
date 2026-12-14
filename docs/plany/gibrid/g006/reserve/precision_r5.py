"""R5 §22 sign audit. Frozen forecasts only. No new models or data."""
from decimal import Decimal as D, localcontext
import numpy as np
import pandas as pd
from run_r5 import OUT,CACHE,ROOT,sha,ADMIT
from report_r5 import SHIFTS


def score(y,f):
    ratio = y/D.from_float(f)
    return ratio-1-ratio.ln()


def differences(b,m):
    delta = []
    for row in b.to_dict('records'):
        t = row[f'T_{m}']
        y = D.from_float(row['rv'])
        own = score(y,t)
        # Exact zeros for equal actions, subtract first to avoid subtracting
        # two rounded means of 16 identical losses.
        total = sum((score(y,row[f'{k}_{m}'])-own for k in SHIFTS
                     if row[f'{k}_{m}']!=t),D(0))
        delta.append(total/16)
    return pd.Series(delta,index=b.index,dtype=object)


def checked(table,column,idx,exact):
    old = table.loc[idx,column].item()
    np.testing.assert_allclose(old,float(exact),atol=1.e-10,rtol=0.)
    table.loc[idx,column] = float(exact)


def audit():
    folder = OUT/'precision'
    if folder.exists():
        raise ValueError('existing precision output')
    manifest = pd.read_csv(OUT/'manifest.csv')
    for row in manifest.itertuples(index=False):
        if sha(ROOT/row.file)!=row.sha256:
            raise ValueError('checksum')
    b = pd.read_parquet(CACHE/'h22.parquet')
    tables = {k:pd.read_csv(OUT/f'{k}.csv',float_precision='round_trip') for k in ['summary','tests','names']}
    summary,tests,names = tables.values()
    high = []
    for m in 'MC':
        key = 'Xmean_T_'+m
        diff = differences(b,m)
        totals = []
        for period in ['all','2','3','4']:
            p = b if period=='all' else b[b.quarter==int(period)]
            by_name = {}
            for ticker,sub in p.groupby('ticker'):
                d = sum(diff.loc[sub.index],D(0))/len(sub)
                by_name[ticker] = d
                checked(names,key,(names.ticker==ticker)&(names.period==period),d)
                high.append(dict(pair=key,period=period,ticker=ticker,delta=str(d)))
            if len(by_name)!=17:
                raise ValueError('universe')
            if period=='all':
                npos = sum(v>0 for v in by_name.values())
            gain = sum(by_name.values(),D(0))/17
            checked(summary,key,summary.period==period,gain)
            totals.append(gain)
            high.append(dict(pair=key,period=period,ticker='M17',delta=str(gain)))
        k = tests.pair==key
        checked(tests,'gain',k,totals[0])
        nq = sum(v>0 for v in totals[1:])
        tests.loc[k,'positive_quarters'] = nq
        tests.loc[k,'positive_names'] = npos
        tests.loc[k,'passed'] = totals[0]>0 and nq>=2 and npos>=9
    tables['delta80'] = pd.DataFrame(high)
    folder.mkdir()
    for name,value in tables.items():
        value.to_csv(folder/f'{name}.csv',index=False)
    files = sorted([*folder.glob('*.csv'),OUT/'manifest.csv',ADMIT,OUT.parent/'precision_r5.py'])
    pd.DataFrame([dict(file=f.relative_to(ROOT),sha256=sha(f)) for f in files]).to_csv(
        folder/'manifest.csv',index=False)


if __name__=='__main__':
    with localcontext() as ctx:
        ctx.prec = 80
        audit()
