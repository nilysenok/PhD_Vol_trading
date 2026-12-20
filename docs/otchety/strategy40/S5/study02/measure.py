"""One role of the saved-path report. No market input or trading calls."""
from collections import defaultdict
from math import fsum
import numpy as np
import pandas as pd
from study02.source import HERE,ROLES,digest,checked_bytes,parse_entry
from study.money import collect,regimes
from study.summary import BASE,summaries,metrics,front,stack,require,near
from study.measure import control,compare
from study02.flow import previous
from s502.schema import NAMES, DAY
from s502.engine import recover
from study02.relationships import effects,delay

def measure(role,mode,meta,reader,step,attempts=None):
    summary = defaultdict(list)
    port,clock,trades,annual,by_ticker,kept = {},{},{},{},{},{}
    scores = []
    ctrl = control(mode,role) if mode!='matrix' else dict(prosadka_pct=0.,mera=0.)
    require((mode=='R')==(attempts is not None),'counter scope')
    context = None
    for i,book in enumerate(NAMES):
        step(book)
        tables,score = next(reader)
        if book==BASE:
            context = regimes(tables,role)
        else:
            kept[book] = {k:tables[k] for k in ('requests','trades','opportunity') if k in tables}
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
            summary['delay'].append(delay(tables).assign(book=book))
        if book=='E_REF':
            snapshot=tables['context']
            summary['previous'].append(previous(snapshot))
            summary['availability'].append(availability(snapshot))
            unit = meta['units']
            raw = pd.DataFrame.from_dict(unit['symbols'],orient='index').rename_axis('ticker').reset_index()
            u = tables['units'].rename(columns={'bars':'signals_grid'}).merge(raw,on='ticker',validate='one_to_one')
            require(len(u)==17 and (u.bars==u.unchanged+u.adjusted).all(),'unit coverage')
            summary['units'].append(u)
            require(sum(unit['reason_counts'].values())==unit['missing_prices']==unit['payouts']-unit['yields'],
                    'dividend audit')
            summary['dividends'].append(pd.DataFrame([dict(payouts=unit['payouts'],yields=unit['yields'],
                  missing=unit['missing_prices'],off_clock=meta['offclock'],**unit['reason_counts'])]))
        del tables,d,h,t,j
    require(next(reader,None) is None,'unregistered book')
    step('comparisons')
    reports = {k:stack(rows) for k,rows in summary.items()}
    reports['scores'] = front(scores)
    signals=recover(snapshot,{k:kept[k]['opportunity'] for k in DAY})
    require(len(signals)==31042,'decision count')
    reports.update(effects(kept,port,clock,trades,annual,by_ticker,role,signals,attempts))
    return reports


def opportunity(rows):
    by=rows.assign(part=np.where(rows.date<'2019','R1','R2')).groupby(['part','rule','t'])
    return by.agg(n=('ticker','size'),dates=('date','nunique'),tickers=('ticker','nunique'),
         automatic=('structural','sum'),changed=('diff_signal','sum'),different_entry=('diff_target','sum')
         ).reset_index()


def availability(snapshot):
    x=snapshot.loc[snapshot.t>0].copy()
    x['part']=np.where(x.date<'2019','R1','R2')
    x['ready_previous']=(x.previous_n>=2)&~x.previous_flat
    x['ready_index']=x.missing_index==0
    x['ready_basket']=x.missing_votes==0
    x['grid_both']=x.can_pass&x.can_fail
    groups=x.groupby(['part','t','ready_previous','ready_index','ready_basket','grid_both','automatic'])
    return groups.agg(n=('ticker','size'),dates=('date','nunique'),tickers=('ticker','nunique'),
                      absent_index=('missing_index','sum'),absent_votes=('missing_votes','sum')).reset_index()
