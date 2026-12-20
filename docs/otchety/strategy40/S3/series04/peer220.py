import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if p.init or p.meeting:
        s['pick']=[j for j in p.first if j in p.base]
        assert set(s['pick'])==p.base
    order=s['pick']
    active=actual&old&p.base
    team=p.base.copy()
    if p.meeting or p.init:
        s.pop('state',None)
    out=[j for j in range(len(d['c'][0])) if -1 in fills[-9:,j]]
    available=[j for j in order if j not in actual]
    if len(out)>=2 and len(available)>=2 and key!='D':
        s['state']=dict(today=True,queue=available,lead=available[0],pair=out[:2],run=0)
    r=s.get('state')
    if r:
        line=r['queue']
        release=set()
        if key=='A':
            for q in line:
                if d['hour_k'][i-1,8,q] and (not d['hour_k'][i-2,8,q] or not all(d['hour_k'][i-1,:,q])):
                    release.add(q)
                    break
        elif key=='E' or (key in 'BF' and r['today']):
            release.add(line[0])
        elif key in 'BF':
            j=r['lead']
            for u,trade in enumerate(fills[-9:,j]):
                if trade:
                    r['run']=0
                if trade==1:
                    r['cost']=round(d['hour_o'][i-1,u,j],12)
            if j in actual and d['fresh'][i-1,j] and round(d['c'][i-1,j],12)>r['cost']:
                r['run']+=1
            else:
                r['run']=0
            if r['run']>=(1 if key=='F' else 2):
                release.update(line)
        elif not r['today']:
            steps=[]
            for j in r['pair']:
                if d['fresh'][i-1,j] and d['fresh'][i-2,j]:
                    steps.append(round(d['c'][i-1,j],12)-round(d['c'][i-2,j],12))
            if len(steps)==2 and min(steps)<0<max(steps):
                release.update(line)
        for j in line:
            why[j]=(1 if r['today'] else 2)+(2 if j in release else 0)
        r['queue']=[j for j in line if j not in release]
        r['today']=False
        team.difference_update(r['queue'])
        if not r['queue']:
            del s['state']
    if p.meeting or p.init or team!=old:
        return team
