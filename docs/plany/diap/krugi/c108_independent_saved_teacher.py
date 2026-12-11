"""Saved raw→counterfactual arithmetic binding, no model fit or strategy replay."""
import math
import numpy as np
import pandas as pd
from c108_independent_teacher import prepare,campaign,paired
from c108_independent_fit import ticks

DAY_FIELDS=('net','eksp','calendar_gap','annual_rate','rf_unit','rf_cost','excess',
            'fee','price_gap','price_body','dividend')


def same(a,b,message):
    if not math.isfinite(float(a)) or not math.isfinite(float(b)) or float(a)!=float(b):
        raise ValueError(message)


def verify_teacher(market,tables):
    calendar=pd.DatetimeIndex(tables['source_calendar']['date'])
    union=pd.DatetimeIndex(sorted({d for raw in market['bary'].values() for d in pd.DatetimeIndex(raw.vremya).normalize()}))
    if not calendar.equals(union):
        raise ValueError('saved teacher GLOBALK changed')
    gaps=np.r_[1.,np.diff(calendar.values).astype('timedelta64[D]').astype(float)]
    if not np.array_equal(tables['source_calendar']['cal'].to_numpy(float),gaps):
        raise ValueError('saved GLOBALK calendar spacing changed')
    if not np.array_equal(tables['source_calendar']['annual_rate'].to_numpy(float),market['stavka'].reindex(calendar).to_numpy(float)):
        raise ValueError('saved nominal teacher rate changed')
    sources={t:prepare(raw,calendar,market['stavka']) for t,raw in market['bary'].items()}
    papers=tables['paper_campaigns'];closed=papers.loc[papers.status=='closed'];parents={}
    if papers.sample_id.duplicated().any():
        raise ValueError('duplicate paper source ID')
    day_table=tables['paper_days']
    for _,paper in closed.iterrows():
        value=campaign(sources[paper.ticker],int(paper.entry_bar),int(paper.exit_bar))
        for key in ('N','D','rf_cost','y_exc'):
            same(paper[key],value[key],'saved paper financial arithmetic changed')
        if pd.Timestamp(paper.label_end)!=value['label_end']:
            raise ValueError('paper availability changed')
        if paper.centre_id.endswith('-1'):
            target=ticks(value['y_exc']/float(paper.a),'M1')
            if 'target_M1' in paper and pd.notna(paper.target_M1) and int(paper.target_M1)!=target:
                raise ValueError('scaled teacher ticks changed')
        for head in ('N','D','FRESH'):
            key='target_'+head
            if key in paper and pd.notna(paper[key]):
                actual=ticks(value['y_exc'] if head=='FRESH' else value[head],head)
                if int(paper[key])!=actual:raise ValueError('paper target ticks changed')
        rows=day_table.loc[day_table.sample_id==paper.sample_id].sort_values('den')
        expected=pd.DataFrame(value['days']).sort_values('den')
        pd.testing.assert_frame_equal(rows[['den',*DAY_FIELDS]].reset_index(drop=True),
            expected[['den',*DAY_FIELDS]].reset_index(drop=True),check_dtype=False,check_exact=True)
        parents[paper.sample_id]=value
    verify_nodes(tables.get('continuation_nodes'),sources,parents)


def verify_nodes(nodes,sources,parents):
    if nodes is None or nodes.empty:
        return
    if nodes.sample_id.duplicated().any():
        raise ValueError('duplicate node source ID')
    for _,node in nodes.iterrows():
        if node.paper_id not in parents or node.exit_bar!=node.node_bar+1:
            raise ValueError('node original-entry/exit binding changed')
        result=paired(sources[node.ticker],parents[node.paper_id],int(node.exit_bar))
        for key,actual in [('y_cont',result['y_cont']),('keep_y',result['keep']['y_exc']),
            ('exit_y',result['exit']['y_exc']),('exit_N',result['exit']['N']),('exit_D',result['exit']['D'])]:
            same(node[key],actual,'paired saved arithmetic changed')
        if int(node.target_CONT)!=result['ticks'] or pd.Timestamp(node.label_end)!=result['label_end']:
            raise ValueError('paired tick/availability changed')
        day=sources[node.ticker]['dates'][int(node.exit_bar)]
        row=next(r for r in result['exit']['days'] if r['den']==day)
        for field in DAY_FIELDS:same(node['exit_day_'+field],row[field],'paired EXIT-day arithmetic changed')
