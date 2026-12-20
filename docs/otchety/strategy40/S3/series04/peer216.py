import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if p.meeting:
        s.clear()
        return p.base
    if s.get('converted'):
        return None
    requests=s.setdefault('requests',[])
    def state(u,q):
        return d['hour_k'][u//9,u%9,q]
    def mark(u,q):
        return round(d['hour_c'][u//9,u%9,q],12)
    def moves(j,begin):
        return [t for t in range(begin,9*i) if state(t,j) and not state(t-1,j)]
    pool=(set(p.first)&p.passed)-p.base
    pool={q for q in pool if state(9*i-1,q)}
    if len(actual)==3 and actual==p.base:
        known={q for _,q in requests}
        additions=[]
        for q in pool-known:
            v=moves(q,9*i-9)
            if v:
                additions.append((v[0],q))
                why[q]=1
        requests.extend(sorted(additions))
        return None
    released=[(t,j) for t in range(9*i-9,9*i) for j in sorted(p.base-actual) if fills[t,j]==-1]
    if not released or not requests:
        return None
    hour,out=released[0]
    why[out]=2
    s['converted']=True
    selected=[]
    for t,j in requests:
        if j not in pool:
            continue
        if key=='D':
            selected.extend((w,j) for w in moves(j,hour))
            continue
        if key!='E' and any(not state(v,j) for v in range(9*i-1,t-1,-1)):
            continue
        if key=='B':
            prior=next((mark(z,j) for z in range(t-1,-1,-1) if math.isfinite(mark(z,j))),None)
            if prior is None or any(mark(w,j)<=prior for w in range(9*i-1,t-1,-1)):
                continue
        if key=='C' and not selected and not (why==4).any():
            close=next(mark(z,j) for z in range(9*i-1,t-1,-1) if math.isfinite(mark(z,j)))
            if close<mark(t,j):
                why[j]=4
                continue
        selected.append((t,j))
    if selected:
        j=(min(selected) if key=='D' else selected[-1] if key=='F' else selected[0])[1]
        why[j]=3
        return (p.base-{out})|{j}
