"""Reconstruct the first Q and the last visits from the saved evidence, without quotes."""
from collections import defaultdict
from math import fsum

import pandas as pd
from candidate.agreement import part
from r05_adapter import require
from s503.schema import SLOTS,PAIRS


def windows(context):
    fields='diff_window diff_state diff_record diff_depth diff_zone'.split()
    bins=defaultdict(list)
    for row in context.itertuples():
        found=False
        for t in SLOTS:
            flag=getattr(row,'w'+str(t))
            require(flag in ('MISSING','FLAT','LOW','ABOVE','NO_BREAK','Q'),'window outcome')
            if flag=='Q':
                if found:
                    flag='LATER_Q'
                else:
                    require(row.t==t,'wrong selected window')
                    found=True
            bins[part(row.date),t,flag].append((row.date,row.ticker,
                       *(getattr(row,k) if t==10 else False for k in fields),
                       row.zero if row.t==t else 0))
        require(found==bool(row.t),'missing first')
    # The five arithmetic sensitivity totals are counted once at the day level.
    out=[]
    for (r,t,k),z in sorted(bins.items()):
        diffs={'day_'+field:sum(q[i+2] for q in z) for i,field in enumerate(fields)}
        out.append(dict(part=r,t=t,state=k,n=len(z),dates=len({q[0] for q in z}),
                        tickers=len({q[1] for q in z}),zero_windows=sum(bool(q[-1]) for q in z),
                        zero_bars=sum(bin(q[-1]).count('1') for q in z),**diffs))
    require(sum(o['n'] for o in out)==len(context)*4,'window count')
    return pd.DataFrame(out)


def classify(word,x,y):
    if x not in word or y not in word:
        return None
    i,j=word.rindex(x),word.rindex(y)
    a,b=sorted((i,j))
    return (i<j,(word.index(x)<word.index(y))!=(i<j),
            word.count(x),word.count(y),'D' in word[a+1:b],'D' in word[b+1:])


def validate(item):
    f=item.facts
    decisions=item.decisions
    enabled={k for k,q in decisions.items() if q.status=='ELIGIBLE'}
    if not f.t:
        require(not enabled,'orphan order')
        return {}
    rights={'Q'}
    patterns={}
    for k,(x,y) in PAIRS.items():
        state=classify(f.word,x,y)
        if state is None:
            continue
        patterns[k]=state
        if k=='C':
            rights.add('CQ')
            if not f.record:
                continue
        rights.update((k+'P',k if state[0] else k+'R'))
    require(enabled==rights and all(decisions[k].target==f.t+2 for k in rights),'order partition')
    require((f.grid!='NA')==('CQ' in rights),'record grid')
    require(f.grid in ('BOTH','NA') or f.record==(f.grid in ('AUTO_U','AUTO_BIN','GRID_HIT')),
            'record reachability')
    return patterns


def diagnostics(signals,orders):
    """Report each class and combinations, including the meetings with no record."""
    orders_out,cross_out,record_out=defaultdict(list),defaultdict(list),defaultdict(list)
    for (d,p),item in signals.items():
        groups=validate(item)
        f=item.facts
        if not f.t:
            continue
        day=d.isoformat()
        r=part(day)
        for prefix in ('','E_'):
            def fill(k):
                return orders[prefix+k].get((p,day,False),(None,None))[1]
            for k,(direct,flip,nx,ny,gap,after) in groups.items():
                side=k if direct else k+'R'
                if k=='C':
                    record_out[prefix+'CQ',r,direct,f.record,f.grid].append(
                        (day,p,fill('CQ'),fill('CP')))
                    if not f.record:
                        continue
                orders_out[prefix+side,r,flip,nx,ny,gap if k=='B' else False,
                           after if k=='B' else False].append((day,p,fill(side),fill(k+'P')))
            if len(groups)==3:
                label=''.join(k if groups[k][0] else k.lower() for k in 'ABC')
                cross_out[prefix+'Q',r,label,f.record].append((day,p,fill('Q'),fill('A'),fill('B'),fill('C')))

    def report(bins,fields,keys):
        columns=fields.split()+['n','dates','tickers']
        for k in keys:
            columns.extend([k+'_n',k+'_net'])
        result=[]
        for tags,rows in sorted(bins.items()):
            data=[*tags,len(rows),len({q[0] for q in rows}),len({q[1] for q in rows})]
            for i,_ in enumerate(keys,2):
                v=[q[i].rezultat for q in rows if q[i] is not None]
                data.extend([len(v),fsum(v)/17])
            result.append(data)
        return pd.DataFrame(result,columns=columns)
    return dict(orders=report(orders_out,'book part flip nx ny between after',['side','base']),
                crossing=report(cross_out,'book part orders record',['Q','A','B','C']),
                record=report(record_out,'book part direct hit grid',['CQ','CP']))
