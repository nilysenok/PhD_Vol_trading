"""One role of the saved-path report. No market input or trading calls."""
from collections import defaultdict
from math import fsum
import numpy as np
import pandas as pd
from study.source import HERE,ROLES,digest,checked_bytes,parse_entry
from study.money import collect,regimes
from study.summary import NAMES,BASE,summaries,metrics,front,stack,require,near
from study.support import opportunity
from study.relationships import effects

CTRL = {'cash':('cash_02','9f5db91864045778f17753d9d24650ccc3d77eb80f59d193da45d928ea57fb3f'),
        'positive':('positive_02','5fb364995a21d9926399b7847f06c9f5c3e26b2fc32b193d536e55048273151b'),
        'R':('pair_01','4b97d731264bf202d6b794cde4540bcdcd3d8bdba5e2e7a1c957fd9d4bf77d02')}


def control(mode,role):
    tag,pin = CTRL[mode]
    raw = checked_bytes(HERE/('scores05_'+tag+'.jsonl'))
    require(digest(raw)==pin,'S5CTRL')
    start,end = map(parse_entry,raw.splitlines())
    require(start['event']=='START' and end['event']=='SUCCESS' and end['calls']==0,'control')
    return end['results'][role]['C118:CTRL-S5']['normalized_cut_fullraw']


def measure(role,mode,meta,reader,step):
    summary = defaultdict(list)
    port,clock,trades,annual,by_ticker,kept = {},{},{},{},{},{}
    scores = []
    ctrl = control(mode,role)
    context = None
    for i,book in enumerate(NAMES):
        step(book)
        tables,score = next(reader)
        if book==BASE:
            context = regimes(tables,role)
        else:
            kept[book] = {k:tables[k] for k in ('requests','trades','opportunity') if k in tables}
        d,h,t,j,terms = collect(i,book,tables,role,context)
        scores.append(dict(book=book,**metrics(score,ctrl)))
        out,port[book] = summaries(book,d,h,t,j,terms,tables,score)
        for key,z in out.items():
            summary[key].append(z.assign(book=book))
        clock[book] = out['clock']
        annual[book] = terms
        by_ticker[book] = d.groupby(['year','t'])[['net','xs']].sum().reset_index()
        trades[book] = t[['entry','exit']]
        if 'opportunity' in tables:
            summary['opportunity'].append(opportunity(tables['opportunity']).assign(book=book))
        if book=='E_REF':
            unit = meta['units']
            raw = pd.DataFrame.from_dict(unit['symbols'],orient='index').rename_axis('ticker').reset_index()
            u = tables['units'].rename(columns={'bars':'signals_grid'}).merge(raw,on='ticker',validate='one_to_one')
            require(len(u)==17 and (u.bars==u.unchanged+u.adjusted).all(),'unit coverage')
            summary['units'].append(u)
            require(sum(unit['reason_counts'].values())==unit['missing_prices']==unit['payouts']-unit['yields'],
                    'dividend audit')
            summary['dividends'].append(pd.DataFrame([dict(payouts=unit['payouts'],yields=unit['yields'],
                  missing=unit['missing_prices'],**unit['reason_counts'])]))
        del tables,d,h,t,j
    require(next(reader,None) is None,'unregistered book')
    step('comparisons')
    reports = {k:stack(rows) for k,rows in summary.items()}
    reports['scores'] = front(scores)
    reports.update(effects(kept,port,clock,trades,annual,by_ticker,role))
    return reports


def compare(first,second):
    require(set(first)==set(second),'table names')
    maximum = {}
    for key in sorted(first):
        a,b = first[key],second[key]
        require(list(a)==list(b) and len(a)==len(b),'shape '+key)
        peak = 0.
        for col in a:
            if a[col].dtype.kind=='f' and b[col].dtype.kind=='f':
                x,y = a[col].to_numpy(float),b[col].to_numpy(float)
                ok = np.isfinite(x)
                require(not np.isinf(x).any() and not np.isinf(y).any()
                    and np.array_equal(ok,np.isfinite(y)),'missing '+key+' '+col)
                current = np.max(np.abs(x[ok]-y[ok]),initial=0.)
                require(current<=2.e-12,'delta '+key+' '+col+' '+str(current))
                if key=='differences' and col in ('net','xs','k','clean') or key=='support' and col=='contrast':
                    require(np.array_equal(np.sign(x[ok]),np.sign(y[ok])),'sign '+key+' '+col)
                peak = max(peak,current)
            else:
                pd.testing.assert_series_equal(a[col],b[col],check_exact=True,check_dtype=False,
                                               obj=key+'.'+col)
        maximum[key] = float(peak)
    return maximum
