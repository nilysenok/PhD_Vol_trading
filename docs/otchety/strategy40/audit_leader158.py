"""Reconcile 158C with 148C and four other controls using saved executions only."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from audit_pairs148 import pairs, SYMBOLS
from audit_trend import FIRST, HERE, RUN, S3, matrices_for, need, saved, signed

AUDIT = '7683b9da514bc78ca2611120034764ef41e74f81a5d3cf46db96e8bafd9ee747'


def extract(root,name,key,n):
    with np.load(BytesIO(signed(root/(name+'.npz'),key)),allow_pickle=False) as data:
        _,g,c = matrices_for(data,'main',n)
        net = (g-c)*100/17
        fills = data['main_fills']
        trades = data['trades']
        need(fills.ndim==2 and fills.shape[1]==17 and trades.shape[1]==5,'shape')
        episodes = {}
        for stock,entry,exit_time,value,censored in trades:
            j,a,b = map(int,(stock,entry,exit_time))
            need((j,a,b)==(stock,entry,exit_time) and 0<=j<17 and 0<=a<b<=len(fills)
                 and censored==int(b==len(fills)) and math.isfinite(value),'execution')
            need(fills[a,j]>0 and (censored or fills[b,j]<0) and (j,a) not in episodes,'identity')
            episodes[j,a] = (b,float(value))
        need(len(episodes)==np.count_nonzero(fills>0) and
             abs(math.fsum(t[1] for t in episodes.values())-math.fsum(net.flat))<1e-8,'book')
    return net,episodes,len(fills)


def partition(episodes,net,bars,early_days):
    """Split trades straddling 2019 by booked P&L, without reassigning the entry."""
    split = bars-9*(len(net)-early_days)
    need(bars%9==0 and split>=9*early_days,'day grid')
    early,late = {},{}
    for j in range(net.shape[1]):
        seq = sorted(k for k in episodes if k[0]==j)
        need(all(episodes[a][0]<b[1] for a,b in zip(seq,seq[1:])),'overlap')
        complete = []
        bridge = None
        for k in seq:
            end,value = episodes[k]
            if end<split:
                complete.append(value)
                early[k] = (end,value)
            elif k[1]>=split:
                late[k] = (end,value)
            else:
                bridge = k
        if bridge is not None:
            end,value = episodes[bridge]
            booked = math.fsum(net[:early_days,j])-math.fsum(complete)
            early[bridge] = (end,booked)
            late[bridge] = (end,value-booked)
        for records,days in ((early,net[:early_days]),(late,net[early_days:])):
            subtotal = math.fsum(v for (s,_),(_,v) in records.items() if s==j)
            need(abs(subtotal-math.fsum(days[:,j]))<1e-8,'half per stock')
    return early,late


def overlap(candidate,reference):
    joint = candidate.keys() & reference.keys()
    extra = candidate.keys()-joint
    skipped = reference.keys()-joint
    result = dict(added=len(extra),skipped=len(skipped),shared=len(joint),
                  added_net=math.fsum(candidate[k][1] for k in extra),
                  skipped_net=math.fsum(reference[k][1] for k in skipped))
    for label,sign in [('before',-1),('same',0),('after',1)]:
        keys = [k for k in joint if np.sign(candidate[k][0]-reference[k][0])==sign]
        delta = [candidate[k][1]-reference[k][1] for k in keys]
        if sign==0:
            need(all(abs(x)<=1e-12 for x in delta),'equivalent fills')
        result[label] = dict(count=len(delta),net=math.fsum(delta),gains=sum(x>0 for x in delta))
    result['switch'] = result['added_net']-result['skipped_net']
    result['common'] = math.fsum(result[k]['net'] for k in ('before','same','after'))
    need(sum(result[k]['count'] for k in ('before','same','after'))==len(joint),'partition')
    return result


def inspect(emit):
    receipt = [json.loads(l) for l in signed(HERE/'trend158_01.jsonl',AUDIT).splitlines()]
    need(receipt[-1]['event']=='PASS','trend receipt')
    calendar = json.loads(signed(S3/'INPUT70.json',FIRST))['local']['u6']
    dates = pd.read_parquet(BytesIO(signed(RUN/'s3-70/u6.parquet',calendar)),columns=[]).index
    need(len(dates)==1765 and dates.is_unique and dates.is_monotonic_increasing and
         dates[0]==pd.Timestamp('2015-01-05') and dates[-1]==pd.Timestamp('2021-12-30'),'calendar')
    root,_,pins,_,_ = saved(158)
    old,_,prior,_,_ = saved(148)
    names = ('C','K0','K1','H','D','E')
    emit('PINS',inputs={k:pins[k] for k in names},prior=prior['C'],calendar=calendar)
    net,episodes,bars,halves = {},{},{},{}
    for k in names:
        net[k],episodes[k],bars[k] = extract(root,k,pins[k],len(dates))
        halves[k] = partition(episodes[k],net[k],bars[k],int(sum(dates.year<2019)))
    previous,trades,rows = extract(old,'C',prior['C'],len(dates))
    need(len(set(bars.values())|{rows})==1,'aligned executions')
    need(np.array_equal(previous,net['H']) and trades==episodes['H'],'148C identity')
    for peer in names[1:]:
        attribution = overlap(episodes['C'],episodes[peer])
        delta = net['C']-net[peer]
        total = math.fsum(delta.flat)
        need(abs(total-attribution['switch']-attribution['common'])<1e-8,'identity')
        emit('BRIDGE',peer=peer,total=total,**attribution)
        for part,mask in [('full',np.ones(len(dates),bool)),('h1',dates.year<2019),('h2',dates.year>=2019)]:
            d,values = dates[mask],delta[mask]
            if part!='full':
                i = 0 if part=='h1' else 1
                sub = overlap(halves['C'][i],halves[peer][i])
                need(abs(math.fsum(values.flat)-sub['switch']-sub['common'])<1e-8,'period identity')
                emit('PART',peer=peer,part=part,**sub)
            bins = {}
            for label,keys in [('year',d.year),('month',d.strftime('%Y-%m'))]:
                bins[label] = pairs({str(k):math.fsum(values[keys==k].flat) for k in sorted(set(keys))})
            bins['ticker'] = pairs({t:math.fsum(values[:,i]) for i,t in enumerate(SYMBOLS)})
            need(all(abs(x['total']-math.fsum(values.flat))<1e-10 for x in bins.values()),'contributions')
            emit('STRESS',peer=peer,part=part,**bins)


if __name__=='__main__':
    filename, = sys.argv[1:]
    need(re.fullmatch(r'leader158_\d\d.jsonl',filename),'new name')
    with (HERE/filename).open('x') as out:
        def emit(event,**fields):
            fields = dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(fields,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',scope='158C H=148C K0 K1 D E saved outcomes',audit=AUDIT,
             code={p.name:sha256(p.read_bytes()).hexdigest() for p in
                   (Path(__file__),HERE/'audit_pairs148.py',HERE/'audit_trend.py')})
        try:
            inspect(emit)
        except BaseException as e:
            emit('ERROR',description=str(e)[:160])
            raise
        emit('PASS')
