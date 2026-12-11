"""Saved-only C110 cross-role scientific comparison with explicit schema mappings."""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from c104_artifacts import verify_table,within


def fail(ok,message):
    if not ok:raise ValueError(message)


def scalar(a,b,path='money'):
    if isinstance(a,dict):
        fail(set(a)==set(b),'different scientific schema '+path)
        return max([scalar(a[k],b[k],path+'/'+k) for k in a]+[0.])
    if isinstance(a,(int,float)) and not isinstance(a,bool):
        if math.isnan(a) and math.isnan(b):return 0.
        error=abs(a-b);fail(error<=1e-10,'money mismatch '+path);return error
    fail(a==b,'scientific scalar mismatch '+path);return 0.


def inventory(out):
    root=Path(out);root=root/'selected' if (root/'selected').is_dir() else root
    events=[json.loads(line) for line in (root/'lifecycle.jsonl').read_text().splitlines()]
    values={}
    for event in events:
        if event['status']=='SUCCESS':
            fail(event['name'] not in values,'duplicate callback')
            values[event['name']]=json.loads(within(root,event['manifest']).read_text())
    fail(set(values)=={'control_S5','control_S6'}|{f'S{s}-{m}' for s in (5,6) for m in (1,2,3)},'missing cross-role callbacks')
    return root,values


def table(root,view,key):return verify_table(root,view['artifacts'][key])


def fields(a,b,keys,columns,label,exact=False):
    a=a.sort_values(keys,kind='stable').reset_index(drop=True);b=b.sort_values(keys,kind='stable').reset_index(drop=True)
    fail(len(a)==len(b),'row inventory mismatch '+label);error=0.
    for key in list(dict.fromkeys(keys+columns)):
        x,y=a[key],b[key]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv,yv=x.to_numpy(float,na_value=np.nan),y.to_numpy(float,na_value=np.nan)
            fail(np.array_equal(np.isnan(xv),np.isnan(yv)),'one-sided undefined '+label+'/'+key)
            delta=float(np.max(abs(xv-yv),initial=0,where=np.isfinite(xv-yv)))
            fail(np.array_equal(xv,yv,equal_nan=True) if exact else delta<=1e-10,'numeric trace mismatch '+label+'/'+key);error=max(error,delta)
        else:
            normalized=lambda s:s.map(lambda v:None if pd.isna(v) else pd.Timestamp(v).isoformat() if isinstance(v,(pd.Timestamp,np.datetime64)) else v).tolist()
            fail(normalized(x)==normalized(y),'exact identity/trace mismatch '+label+'/'+key)
    return error


def scientific_shrink(model):
    cells=[];papers={}
    for a in range(2):
        for b in range(2):
            k=f'{a},{b}';n,s=model['cells'].get(k,[0,0]);num,den=model['cell_prior'][k]
            cells.append(dict(n=n,sum=s,numerator=num,denominator=den))
    tickers=sorted({key.split('|')[0] for key in model['paper_cells']})
    for ticker in tickers:
        papers[ticker]=[]
        for a in range(2):
            for b in range(2):
                k=f'{ticker}|{a}|{b}';n,s=model['paper_cells'].get(k,[0,0])
                num,den=model['theta'].get(k,model['cell_prior'][f'{a},{b}'])
                papers[ticker].append(dict(n=n,sum=s,numerator=num,denominator=den))
    num,den=model['global_prior']
    return dict(n=model['n'],sum=sum(v[1] for v in model['cells'].values()),strength=model['strength'],prior_numerator=num,prior_denominator=den,cells=cells,paper_cells=papers)


def models(own,author,name):
    fail(set(own.year)==set(author.year),'annual model inventory mismatch')
    index=author.set_index('year');models_count=0
    for row in own.itertuples(index=False):
        other=index.loc[row.year]
        fail(row.n==other.n and row.status==other.status and pd.Timestamp(row.cutoff)==pd.Timestamp(other.cutoff),'annual cold/support/cutoff mismatch')
        fail(json.loads(row.selected_ids)==json.loads(other.selected_ids),'whole selected support IDs mismatch')
        a,b=json.loads(row.model_json),json.loads(other.model_json)
        if a is not None:
            if name.endswith('2'):a=scientific_shrink(a)
            fail(a==b,'exact public scientific fitted core mismatch '+name+'/'+str(row.year));models_count+=2 if name.endswith('1') else 1
        else:fail(b is None,'one-sided cold model')
    return models_count


def candidate(ownroot,authorroot,own,author,name):
    a={k:table(ownroot,own,k) for k in own['artifacts']};b={k:table(authorroot,author,k) for k in author['artifacts']}
    error=fields(a['events'],b['events'],['source_id'],['bar','signal_start','signal_time','signal_date','admission_ready','common_ready','reason']+[f'x{j}' for j in range(4)]+[f'b{j}' for j in range(4)],'source',exact=True)
    error=max(error,fields(a['executions'],b['executions'],['ticker','bar'],['timestamp','old_x','x','delta_x','fee','price','source_id','reason','mode','cap','V','S','accepted','clock_start_date'],'fills'))
    error=max(error,fields(a['modes'],b['modes'],['source_id'],['entry_bar','timestamp','mode','cap','cutoff'],'entry frozen mode'))
    count=0
    if not name.endswith('3'):
        count=models(a['model_states'],b['model_states'],name)
        error=max(error,fields(a['samples'],b['samples'],['sample_id'],['signal_time','label_end','entry_bar','exit_bar','cap','y_exc','nominal','rf_cost','ticks','utility','utility_ticks'],'whole label'))
        error=max(error,fields(a['paper_days'],b['paper_days'],['sample_id','den'],['net','eksp','calendar_gap','annual_rate','rf_cost','excess','price_gap','price_body','dividend','fee','active','win','utility'],'whole day'))
    else:
        active=a['clock'].loc[a['clock'].x>0]
        other=b['clock'].rename(columns={'pending':'pending_exit'})
        error=max(error,fields(active,other,['ticker','bar'],['V','S','accepted','clock_start_date','pending_exit','cap'],'active clock'))
    return error,count


def compare(independent,author):
    ownroot,own=inventory(independent);otherroot,other=inventory(author);maximum=0.;arrays=0;trained=0
    for name in sorted(own):
        fail(set(own[name]['views'])==set(other[name]['views']),'fixed view inventory mismatch')
        for key,a in own[name]['views'].items():
            b=other[name]['views'][key];wanted=dict(b['metrics'])
            # Only author service fields are mapped; no monetary field is projected away.
            if name.startswith('S'):
                fail(wanted.pop('strategy')==name[:2],'service strategy mismatch');screen=wanted.pop('primary_screen')
                baseline=own['control_'+name[:2]]['views']['normalized_cut_fullraw']['metrics'];m=a['metrics']
                expected=dict(sharpe=m['sharpe_ew']>=1.5,years=all(math.isfinite(v) and v>0 for v in m['years'].values()),
                    measure=m['mera']<=baseline['mera'],drawdown=m['prosadka_pct']>=baseline['prosadka_pct'],
                    without_best5=m['without_best5']>=(.7 if name[:2]=='S5' else 1.))
                fail(screen==expected,'author service primary screen mismatches own books')
            maximum=max(maximum,scalar(a['metrics'],wanted,name+'/'+key))
            pos_a,pos_b=table(ownroot,a,'positions'),table(otherroot,b,'positions')
            maximum=max(maximum,fields(pos_a,pos_b,['ticker','bar'],['vremya','position'],'actual arrays',exact=True));arrays+=len(pos_a.ticker.unique())
            maximum=max(maximum,fields(table(ownroot,a,'dni'),table(otherroot,b,'dni'),['ticker','den'],['net','eksp','vhody','oborot','komissiya'],'day book'))
            if not name.startswith('control'):
                error,n=candidate(ownroot,otherroot,a,b,name);maximum=max(maximum,error);trained+=n
    return dict(status='PASS',arrays=arrays,views=14,trained_scientific_heads=trained,max_abs_error=maximum,historical_reruns=0,
        mappings=['role-specific snapshot IDs; exact scientific core','M2 named-cell dictionaries to fixed four-cell moments','own all-bar clock filtered to actual-active rows','author strategy/primary_screen service fields verified separately'])
