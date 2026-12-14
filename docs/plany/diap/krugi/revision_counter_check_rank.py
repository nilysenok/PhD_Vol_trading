"""Independent concentration rankings and one-to-one purchase-day contrasts."""
import math
import pandas as pd
from revision_market_check_core import need,close
PAIRS=((2,0),(3,1),(4,0),(5,1),(6,0),(7,1),(8,0),(9,0),(10,1),(11,1),(8,9),(10,11))
U=['i','t','entry','rank','top1','top5','top10']
S='i p n removed open open_removed top k positive share'.split()
V='a b p kind n net_a net_b k_a k_b out_a out_b both'.split()
W='a b side state n net k5'.split()


def missing(value):return value is None or pd.isna(value)


def ranking(trades):
    us=[];ss=[];maps={}
    for i in range(12):
        frame=trades.loc[trades.i==i]
        frame=frame.sort_values(['net','entry','t'],ascending=[False,True,True],kind='stable');n=len(frame);sizes={p:min(n,max(1,round(n*f))) if n else 0 for p,f in ((1,.01),(5,.05),(10,.10))};rows=list(frame.itertuples());maps[int(i)]={}
        expected={(r.t,r.entry) for r in rows if int(r.w5)};actual={(r.t,r.entry) for r in rows[:sizes[5]]};need(expected==actual,'Top5 binding mismatch')
        for rank,r in enumerate(rows,1):
            record=dict(i=int(i),t=r.t,entry=r.entry,rank=rank,top1=int(rank<=sizes[1]),top5=int(rank<=sizes[5]),top10=int(rank<=sizes[10]));us.append(record);maps[int(i)][r.t,r.entry]=record
        positive=math.fsum(float(r.net) for r in rows if r.net>0)
        for p in (1,5,10):
            removed=rows[:sizes[p]];top=math.fsum(float(r.net) for r in removed);ss.append(dict(i=int(i),p=p,n=n,removed=len(removed),open=sum(missing(r.exit) for r in rows),open_removed=sum(missing(r.exit) for r in removed),top=top,k=math.fsum(float(r.net) for r in rows[sizes[p]:]),positive=positive,share=top/positive if positive>0 else None))
    return pd.DataFrame(us,columns=U),pd.DataFrame(ss,columns=S),maps


def availability(a,b,ref):
    if (a,b) in ((8,9),(10,11),(2,0),(3,1)):return True
    n=125 if a in (4,5) else 126 if a in (6,7) else 128;s='S5' if a in (4,6,8,9) else 'S6'
    return bool(ref.get(f'{n}:{s}',False) and ref.get('124:'+s,False))


def contrasts(trades,signals,ranks,ref):
    vs=[];ws=[];statuses={};bybook={i:{} for i in range(12)};routes={};eventmap={};source_map={}
    for r in signals.itertuples():
        eventmap[r.i,r.t,r.signal]=r
        if not missing(r.entry):routes[r.i,r.t,r.entry]=r.route;source_map[r.i,r.t,r.entry]=r
    for r in trades.itertuples():
        key=(r.t,r.entry[:10]);need(key not in bybook[r.i],'Repeated purchase date');bybook[r.i][key]=r
    for a,b in PAIRS:
        statuses[f'{a}/{b}']='available' if availability(a,b,ref) else 'unavailable'
        if statuses[f'{a}/{b}']=='unavailable':continue
        kinds=['same','exit','entry','only_a','only_b'] if (a,b)!=(10,11) else ['same','exit','entry_day_day','entry_day_night','entry_night_day','entry_night_night','only_a','only_b']
        cells={p:{k:[] for k in kinds} for p in (1,5,10)};one={'a':[],'b':[]}
        for key in sorted(bybook[a].keys()|bybook[b].keys()):
            left=bybook[a].get(key);right=bybook[b].get(key)
            if left is None:kind='only_b';one['b'].append(right)
            elif right is None:kind='only_a';one['a'].append(left)
            elif left.entry!=right.entry:kind='entry' if (a,b)!=(10,11) else 'entry_'+routes[a,left.t,left.entry]+'_'+routes[b,right.t,right.entry]
            else:
                kind='same' if (missing(left.exit) and missing(right.exit)) or left.exit==right.exit else 'exit'
                if kind=='same':close(left.net,right.net)
            for p in (1,5,10):cells[p][kind].append((left,right))
        for p in (1,5,10):
            for kind,pairs in cells[p].items():
                values=dict(net_a=0.,net_b=0.,k_a=0.,k_b=0.,out_a=0,out_b=0,both=0);na=[];nb=[];ka=[];kb=[]
                for left,right in pairs:
                    ra=left is not None and ranks[a][left.t,left.entry]['top'+str(p)];rb=right is not None and ranks[b][right.t,right.entry]['top'+str(p)]
                    na.append(0. if left is None else float(left.net));nb.append(0. if right is None else float(right.net));ka.append(0. if left is None or ra else float(left.net));kb.append(0. if right is None or rb else float(right.net))
                    values['out_a']+=int(ra and not rb);values['out_b']+=int(rb and not ra);values['both']+=int(ra and rb)
                values.update(net_a=math.fsum(na),net_b=math.fsum(nb),k_a=math.fsum(ka),k_b=math.fsum(kb));vs.append(dict(a=a,b=b,p=p,kind=kind,n=len(pairs),**values))
        if (a,b) in ((2,0),(3,1)):
            for side,current,other in (('a',a,b),('b',b,a)):
                classes={state:[] for state in ('blocked','none','other')}
                for r in one[side]:
                    source=source_map[current,r.t,r.entry];match=eventmap.get((other,r.t,source.signal));state='none' if match is None else 'blocked' if match.reason in ('blocked','occupied_or_closed_day') else 'other';classes[state].append(r)
                for state,rows in classes.items():ws.append(dict(a=a,b=b,side=side,state=state,n=len(rows),net=math.fsum(float(r.net) for r in rows),k5=math.fsum(float(r.net) for r in rows if not ranks[current][r.t,r.entry]['top5'])))
    return pd.DataFrame(vs,columns=V),pd.DataFrame(ws,columns=W),statuses
