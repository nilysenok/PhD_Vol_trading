"""Independent passive RECOVERY/ACCEPT and paired-node populations."""
import math
import pandas as pd
from c108_independent_features import prepare,fresh_rows,at_time,extend
from c108_independent_teacher import prepare as financial_context
from c108_independent_teacher import policy_exit,campaign,node_indices,paired
from c108_independent_fit import ticks


def build(market,name,context=None,ablation=False):
    context=prepare(market['bary']) if context is None else context
    sources={t:financial_context(raw,context['calendar'],market['stavka']) for t,raw in market['bary'].items()}
    opportunities=[];papers=[];nodes=[];days=[]
    for row in fresh_rows(context):
        paper,rows=one_paper(market,name,row,sources[row['ticker']])
        if ablation and name.endswith('-1'):
            paper['features']=None if not row['ready'] else list(row['features'])
            if paper['status']=='closed':
                paper['targets']={'FRESH':ticks(paper['y_exc'],'FRESH')}
        opportunities.append(dict(row,**{k:paper[k] for k in ('sample_id','eligible','lower','target','holding','Aentry')}))
        papers.append(paper)
        days.extend(dict(r,sample_id=paper['sample_id']) for r in rows)
        if name.endswith('-3') and paper['status']=='closed':
            nodes.extend(paper_nodes(context,sources[row['ticker']],paper,rows))
    return dict(context=context,opportunities=opportunities,papers=papers,nodes=nodes,days=days)


def one_paper(market,name,row,source):
    holding=3 if name.endswith('-1') else 2
    sample=f'{name}|H{holding}|{row["ticker"]}|{row["signal_time"].isoformat()}'
    kind='M1' if name.endswith('-1') else 'FRESH'
    p=dict(sample_id=sample,ticker=row['ticker'],centre_id=name,signal_time=row['signal_time'],
        defined=row['ready'],features=extend(row,kind),status='unexecuted',entry_bar=None,exit_bar=None,
        label_end=pd.NaT,eligible=False,lower=math.nan,target=math.nan,Aentry=math.nan,
        holding=3 if kind=='M1' else 2)
    if not row['ready']:
        return p,[]
    c=row['C'];a=row['levels']['A'];z=row['levels']['P'] if name.startswith('S5') else row['W']
    eligible=c<z if kind=='M1' else z<c<z+2*a
    p.update(eligible=eligible,lower=c-a if kind=='M1' else z-.5*a,
             target=z if kind=='M1' else z+2*a,Aentry=a,a=a/c)
    if not eligible:
        return p,[]
    times=source['times'];entry=int(times.searchsorted(row['signal_time']))
    if entry>=len(times) or times[entry].normalize()!=row['day'] or times[entry]>=row['day']+pd.Timedelta(hours=18):
        return p,[]
    if 'zapret_div' in source and bool(source['zapret_div'][entry]):
        return p,[]
    raw=market['bary'][row['ticker']]
    exit,deadline=policy_exit(raw,entry,p['lower'],p['target'],p['holding'])
    p.update(entry_bar=entry,entry_time=times[entry],deadline=deadline,status='unfinished')
    if exit is None:
        return p,[]
    value=campaign(source,entry,exit)
    p.update(status='closed',exit_bar=exit,exit_time=times[exit],label_end=value['label_end'],
             **{k:value[k] for k in ('y_exc','N','D','rf_cost')})
    p['targets']={'M1':ticks(value['y_exc']/p['a'],'M1')} if kind=='M1' else {
        'N':ticks(value['N'],'N'),'D':ticks(value['D'],'D'),'FRESH':ticks(value['y_exc'],'FRESH')}
    return p,value['days']


def paper_nodes(context,source,paper,days):
    keep=dict(**{k:paper[k] for k in ('entry_bar','exit_bar','label_end','y_exc','N','D','rf_cost')},days=days)
    rows=[]
    for i in node_indices(source,paper['entry_bar'],paper['exit_bar'],paper['deadline'],paper['lower'],paper['target']):
        time=source['times'][i]+pd.Timedelta(minutes=10)
        point=at_time(context,time)[paper['ticker']]
        if not point['ready']:
            continue
        pair=paired(source,keep,i+1)
        rows.append(dict(sample_id=paper['sample_id']+'|CONT|'+time.isoformat(),paper_id=paper['sample_id'],
            ticker=paper['ticker'],centre_id=paper['centre_id'],signal_time=paper['signal_time'],
            node_time=time,defined=True,features=extend(point,'CONT',paper),
            label_end=paper['label_end'],status='closed',node_bar=i,exit_bar=i+1,
            targets={'CONT':pair['ticks']},y_cont=pair['y_cont'],keep_y=keep['y_exc'],
            exit_y=pair['exit']['y_exc'],exit_N=pair['exit']['N'],exit_D=pair['exit']['D'],
            exit_day=next(r for r in pair['exit']['days'] if r['den']==source['dates'][i+1])))
    return rows
