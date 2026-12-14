"""Independent per-campaign mark path, tie ordering and stored-net binding."""
import math,bisect
import pandas as pd
from revision_market_check_core import need,close,stamp,iso,day
T='i t entry exit net fee xs w5 bars nights width lo hi lc hc lo_at hi_at one three six evening first'.split()


def trace(rows,stored_net):
    value=0.;marks=[(0.,'0/zero')];closes=[0.];held=[];first=None;night=0;entry_day=rows[0]['date'];evening=None
    has_hl=all(r['low'] is not None and r['high'] is not None for r in rows)
    for k,r in enumerate(rows):
        pre=value+(r['gn']+r['gi']+r['dv']);post=pre-r['fee'];marks.extend([(pre,f'{k}/pre'),(post,f'{k}/post')])
        if r['date']!=entry_day and r['x'] and first is None:first=pre
        if k and r['date']!=rows[k-1]['date'] and r['x']:night+=1
        if not r['y']:value=post;break
        if has_hl:marks.extend([(post+math.log(r['low']/r['open']),f'{k}/range'),(post+math.log(r['high']/r['open']),f'{k}/range')])
        value=post+r['b'];held.append(value);closes.append(value);marks.append((value,f'{k}/close'))
        if r['date']==entry_day:evening=value
    close(value,stored_net);closes.append(stored_net)
    if rows[-1]['date']==entry_day and rows[-1]['y']==0:evening=None
    lo=min(marks,key=lambda x:x[0]);hi=max(marks,key=lambda x:x[0])
    return dict(bars=len(held),nights=night,lo=lo[0] if has_hl else None,hi=hi[0] if has_hl else None,lo_at=lo[1] if has_hl else None,hi_at=hi[1] if has_hl else None,
        lc=min(closes),hc=max(closes),one=held[0] if held else None,three=held[2] if len(held)>=3 else None,six=held[5] if len(held)>=6 else None,evening=evening,first=first)


def width(frames,time):
    count=0
    for times,values in frames.values():
        j=times.searchsorted(time,side='right')-1
        if j>=0:count+=int(values[j])
    return count


def campaigns(i,tables,frames,barsets,daily):
    stored={};selected=set()
    for r in tables['trades'].itertuples():
        k=(str(r.ticker),stamp(r.vhod));need(k not in stored,'Duplicate trade');stored[k]=r
    for r in tables['best5_selected'].itertuples():
        k=(str(r.ticker),stamp(r.vhod));need(k not in selected and k in stored,'Invalid w5 key');selected.add(k)
    xs={(r.t,pd.Timestamp(r.d)):float(r.xs) for r in daily.itertuples()};dates={t:sorted(pd.Timestamp(x) for x in f.d) for t,f in daily.groupby('t')};out=[];seen=set()
    indices={t:(pd.DatetimeIndex(b.vremya),b.position.to_numpy(float)) for t,b in frames.items()}
    for t,bb in sorted(barsets.items()):
        starts=[j for j,r in enumerate(bb) if r['x']==0 and r['y']==1];sales=[j for j,r in enumerate(bb) if r['x']==1 and r['y']==0]
        bought=set();sold=set()
        for n,start in enumerate(starts):
            entry=bb[start]['time'];key=(t,entry);need(entry.normalize() not in bought and entry.normalize() not in sold,'Entry on sold/repeated date');bought.add(entry.normalize())
            end=sales[n] if n<len(sales) else len(bb);last=min(end,len(bb)-1);need(key in stored,'Missing trade');s=stored[key];seen.add(key)
            exit=None if end==len(bb) else bb[end]['time'];need((pd.isna(s.vyhod) and exit is None) or (not pd.isna(s.vyhod) and stamp(s.vyhod)==exit),'Trade exit mismatch')
            if exit is not None:sold.add(exit.normalize())
            segment=bb[start:last+1];net=float(s.rezultat);close(math.fsum(r['net'] for r in segment),net)
            all_dates=dates[t];a=bisect.bisect_left(all_dates,entry.normalize());b=bisect.bisect_right(all_dates,exit.normalize() if exit is not None else bb[-1]['date']);active_dates=all_dates[a:b]
            metrics=trace(segment,net);out.append(dict(i=i,t=t,entry=iso(entry),exit=iso(exit),net=net,fee=math.fsum(r['fee'] for r in segment),xs=math.fsum(xs[t,d] for d in sorted(active_dates)),w5=int(key in selected),width=width(indices,entry),**metrics))
    need(seen==set(stored),'Unmatched stored trade');return pd.DataFrame(out,columns=T)
