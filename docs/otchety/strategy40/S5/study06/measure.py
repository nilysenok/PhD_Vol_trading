"""One role of the saved-path report. No market input or trading calls."""
from collections import defaultdict
from math import fsum
import numpy as np
import pandas as pd
from study06.source import HERE,ROLES,digest,checked_bytes,parse_entry
from study05.money import collect,regimes
from study.summary import BASE,summaries,metrics,front,stack,require,near
from study.measure import control,compare
from study06.paths import chronology,calendar
from s506.schema import NAMES, DAY
from s506.engine import recover
from s504.settle import postings
from study06.relationships import effects

def measure(role,mode,meta,reader,step,attempts=None):
    summary = defaultdict(list)
    port,clock,trades,annual,by_ticker,kept = {},{},{},{},{},{}
    scores = []
    traces={}
    motion={}
    calendar_rows={}
    ctrl = control(mode,role) if mode!='matrix' else dict(prosadka_pct=0.,mera=0.)
    require((mode=='R')==(attempts is not None),'counter scope')
    context = None
    for i,book in enumerate(NAMES):
        step(book)
        tables,score = next(reader)
        if book==BASE:
            context = regimes(tables,role)
        else:
            traces[book]=postings(tables['positions'],tables['trades'])
            kept[book] = {k:tables[k] for k in ('requests','trades','opportunity','cash','context') if k in tables}
        d,h,t,j,terms = collect(i,book,tables,role,context)
        flags=metrics(score,ctrl)
        if mode=='matrix':
            # No CTRL was generated for this artificial case.
            flags['gate_dd']=flags['gate_measure']=None
        scores.append(dict(book=book,**flags))
        out,port[book] = summaries(book,d,h,t,j,terms,tables,score)
        for key,z in out.items():
            summary[key].append(z.assign(book=book))
        month = d.groupby(d.month.str[-2:])[['net','xs','fee','rf']].sum()/17
        summary['season'].append(month.rename_axis('month').reset_index().assign(book=book))
        clock[book] = out['clock']
        annual[book] = terms
        by_ticker[book] = d.groupby(['year','t'])[['net','xs']].sum().reset_index()
        trades[book] = t[['entry','exit']]
        if 'opportunity' in tables:
            summary['opportunity'].append(opportunity(tables['opportunity']).assign(book=book))
        if book!=BASE:
            for k,frame in chronology(tables,role,calendar_rows,book,motion).items():
                summary[k].append(frame.assign(book=book))
        if book=='E_REF':
            snapshot=tables['context']
            frames,calendar_rows=calendar(snapshot,tables['positions'])
            for k,frame in frames.items():
                summary[k].append(frame)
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
    signals=recover(snapshot,{k:kept[k]['opportunity'] for k in DAY})
    require(len(signals)==31042,'decision count')
    reports.update(effects(kept,port,clock,trades,annual,by_ticker,role,signals,attempts,traces,calendar_rows,motion))
    return reports


def opportunity(rows):
    by=rows.assign(part=np.where(rows.date<'2019','R1','R2')).groupby(['part'])
    return by.agg(n=('ticker','size'),dates=('date','nunique'),tickers=('ticker','nunique'),
         permitted=('permission','sum'),changed=('diff_signal','sum')).reset_index()
