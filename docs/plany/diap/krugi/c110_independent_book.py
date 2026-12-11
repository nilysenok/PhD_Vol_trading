"""Own C110 lazy source/teacher/models/execution + frozen independent money book."""
import hashlib
import pandas as pd
import numpy as np
from c104_provenance import selected_digest
from c107_book import prepare_market_boundary
from c107_independent_book import assemble,score_result
from c106_book import control_result,input_inventory,rate_evidence
from c110_independent_source import prepare,generate
from c110_independent_models import fit_years
from c110_independent_papers import make_papers
from c110_independent_execution import simulate
from c110_independent_persist import frame,snapshots

SOURCE_FIELDS=('vremya','open','high','low','close','volume','div','zapret_div')
CENTRES=('S5-1','S5-2','S5-3','S6-1','S6-2','S6-3')


class SourceCache:
    def __init__(self):
        self.contexts={};self.events={};self.teachers={};self.owner={}
        self.input_key=None;self.teacher_key=None

    def source(self,market,strategy,callback):
        key=selected_digest({t:b[[c for c in SOURCE_FIELDS if c in b]] for t,b in sorted(market['bary'].items())})
        if self.input_key is not None and self.input_key!=key:raise ValueError('changed immutable raw source')
        self.input_key=key
        if not self.contexts:self.contexts={t:prepare(b,t) for t,b in sorted(market['bary'].items())}
        if strategy not in self.events:
            self.events[strategy]={t:generate(ctx,strategy) for t,ctx in self.contexts.items()}
            self.owner['source_'+strategy]=callback
        return self.events[strategy]

    def teacher(self,market,strategy,callback):
        generated=self.source(market,strategy,callback)
        key=selected_digest(dict(raw_key=self.input_key,rate=market['stavka'],calendar=pd.DatetimeIndex(market['dni'])))
        if self.teacher_key is not None and self.teacher_key!=key:raise ValueError('changed immutable teacher rate/calendar')
        self.teacher_key=key
        if strategy not in self.teachers:
            self.teachers[strategy]=make_papers(self.contexts,generated,market['stavka'],market['dni'],strategy)
            self.owner['teacher_'+strategy]=callback
        return self.teachers[strategy]


def tagged(value,ticker):
    out=value.copy()
    if 'ticker' not in out:out.insert(0,'ticker',ticker)
    if len(out) and not (out.ticker==ticker).all():raise ValueError('wrong source ticker')
    return out


def public_events(events):
    rows=[]
    for original in events.to_dict('records'):
        row=dict(original);row['strategy']=row['source_id'].split('|')[1]
        row['reason']={'READY':'ready','WINDOW':'window','COMMON_NOT_READY':'NO_FEATURE'}[row['admission_reason']]
        for j in range(4):row[f'x{j}']=row['X4'][j];row[f'b{j}']=row['bins4'][j]
        rows.append(row)
    columns=['source_id','ticker','strategy','bar','signal_start','signal_time','signal_date','source_ready',
        'quota_burned','common_ready','admission_ready','reason','L_star','A14','Vbar20','C','volume','Wstd','A20','Q0']
    columns += [f'x{j}' for j in range(4)]+[f'b{j}' for j in range(4)]
    return frame(rows,columns)


def context_tables(cache,generated):
    native=[];common=[]
    for ticker,ctx in sorted(cache.contexts.items()):
        s=ctx['standard'].copy().rename(columns={'Cprev_day':'previous_day_close'})
        s['zone']=s.close>=s.Wstd+.6*s.A14;s['previous_zone']=s.zone.shift(fill_value=True)
        s['cross_S5']=(s.close.shift()<=s.R3)&(s.close>s.R3)
        s['cross_S6']=s.zone&~s.previous_zone
        s['source_ready']=np.isfinite(s[['R3','A14','Vbar20','Wstd']]).all(axis=1)&(s.A14>0)&(s.Vbar20>0)
        native.append(tagged(s,ticker));d=ctx['days'].copy();d.index.name='den'
        d['A20_defined']=d.native_history>=21;d['Q0_defined']=d.native_history>=20
        common.append(tagged(d.reset_index(),ticker))
    return dict(source_native=pd.concat(native,ignore_index=True),source_common=pd.concat(common,ignore_index=True))


def primary_tables(market,name,cache,years):
    generated=cache.source(market,name[:2],name);teacher=None;models={}
    if not name.endswith('3'):
        teacher=cache.teacher(market,name[:2],name)
        models=fit_years(teacher['samples'],name,years,calendar=market['dni'])
    positions={};parts={}
    for ticker,ctx in sorted(cache.contexts.items()):
        result=simulate(ctx,generated[ticker],name,models)
        positions[ticker]=result['position']
        for key,value in result.items():
            if isinstance(value,pd.DataFrame):
                if key=='events':value=public_events(value)
                parts.setdefault('trace_positions' if key=='positions' else key,[]).append(tagged(value,ticker))
    tables=assemble(market,positions)
    tables.update({key:pd.concat(rows,ignore_index=True) for key,rows in parts.items()})
    tables.update(context_tables(cache,generated));tables['model_states']=snapshots(models)
    if teacher is not None:tables.update(teacher)
    return tables,models,positions


def central_result(market,name,cache=None,years=None):
    if name not in CENTRES:raise ValueError('unknown C110 centre')
    market=prepare_market_boundary(market);cache=SourceCache() if cache is None else cache
    if years is None:years=sorted({d.year for d in pd.DatetimeIndex(market['dni']) if d.year>=2015})
    tables,models,positions=primary_tables(market,name,cache,years)
    view=dict(tables=tables,market=market,metadata=dict(contract='C110',role='independent',name=name,
        input_bar_inventory=input_inventory(market),source_raw_table='positions',source_fields=list(SOURCE_FIELDS),
        source_digest=cache.input_key,teacher_digest=cache.teacher_key,
        teacher_input_digest=teacher_fingerprint(cache.input_key,market['stavka'],market['dni']) if not name.endswith('3') else None,
        cache_owners=dict(cache.owner),
        model_snapshot_ids={str(y):s['model_id'] for y,s in models.items()},
        policy_years=list(years),b0='UNKNOWN standalone source-event adapter, not complete1734/355',
        modes=tables['modes']['mode'].value_counts().to_dict() if 'mode'in tables['modes'] else {},
        model_adapter='OWN107 pad4constantzero; publicX4; independent scalar4 exactproof; histogramoverhead<=2x',
        book='frozen independent C107 linear whole-position book + independent six/P9/year/W5 reducers'))
    rate_evidence(view)
    return dict(views={'primary':view})


def teacher_fingerprint(raw_sha,rates,calendar):
    # Public semantic normalization only; not a teacher/financial calculation.
    table=pd.DataFrame(dict(date=pd.DatetimeIndex(rates.index).to_numpy(),rate=rates.to_numpy(float)))
    return selected_digest(dict(raw=raw_sha,rates=table,global_calendar=pd.DatetimeIndex(calendar).to_numpy()))
