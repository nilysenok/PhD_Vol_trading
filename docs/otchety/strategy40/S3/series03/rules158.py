from roles3 import drive,select
import numpy as np


def process(f,s):
    ids = np.arange(len(f.x))
    empty = np.zeros_like(f.valid)
    if f.init:
        s.update(pos=0,seen=empty.copy(),seats=np.full(3,-1),owner=None)
        for t,j in enumerate(f.first[:3]):
            if f.passed[j]:
                s['seats'][t] = j
        result = dict.fromkeys('ABCDE',f.target)
    else:
        rank = f.first[f.passed[f.first]]
        if len(rank) and (len(rank)==1 or f.x[rank[0]]>f.x[rank[1]]):
            s['seen'][rank[0]] = True
        if not f.meeting:
            return {}
        prev = f.previous
        i = s['pos']%3
        s['pos'] += 1
        j = f.first[i] if len(f.first)>i and f.passed[f.first[i]] else -1
        if j<0 or j not in s['seats']:
            s['seats'][i] = j
        old = prev['D']
        order = np.r_[f.first,ids[~f.valid]]
        top = order[old[order]][:2]
        result = dict(A=np.isin(ids,s['seats']),B=select(f,prev['B']&s['seen']),
            D=select(f,np.isin(ids,top),len(top)+1),E=prev['E'] if s['pos']%2 else f.target)
        s['seen'] = empty.copy()
    if s['owner'] is not None and not (s['mates']&f.target&~f.previous['C']).any():
        result['C'] = select(f,ids==s['owner'])
    else:
        result['C'] = f.target
        order = f.first[f.target[f.first]]
        s['owner'] = order[0] if len(order)>1 else None
        s['mates'] = np.isin(ids,order[1:])
    return result


def schedule(d):
    return drive(d,'ABCDE',process)
