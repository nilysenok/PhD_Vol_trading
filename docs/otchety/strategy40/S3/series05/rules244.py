import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    values = np.rint(np.where(p.valid,p.x,0)*1e12).astype(np.int64)
    team = old.copy()
    if p.meeting:
        s.clear()
        team = p.base.copy()
        order = np.argsort(-values,kind='stable')
        incoming = order[(team&~old)[order]]
        out = order[(old&~team)[order]]
        s['sellers'] = old&~team&h
        book = s['book'] = {}
        for u,j in enumerate(incoming):
            k = out[u] if u<len(out) else None
            if key in 'CFJ':
                if k is None or not h[k]:
                    continue
                book[j] = k
                team[j] = False
            elif key in 'ADG':
                if k is None or not p.valid[k] or values[j]<=values[k]:
                    continue
                book[j] = (k,values[j]-values[k])
            else:
                victims = out[p.valid[out]&(values[out]<values[j])]
                if not len(victims):
                    continue
                book[j] = victims
            trace[j] = 1
        return team
    for j,pair in list(s.get('book',{}).items()):
        if key in 'CFJ':
            sold = (fills[-9:]<0).any(0)
            if key=='F' or (key=='J' and (sold&s['sellers']).any()) or sold[pair]:
                trace[j],team[j] = 2,True
                del s['book'][j]
        elif h[j] or (fills[-9:,j]>0).any():
            del s['book'][j]
        elif key in 'ADG':
            k,gap = pair
            flip = p.valid[j] and p.valid[k] and values[k]-values[j]>=(1 if key=='G' else gap)
            if (j not in p.first[:3] if key=='D' else flip):
                trace[j],team[j] = 3,False
                del s['book'][j]
        else:
            wins = p.valid[pair]&(values[pair]<values[j])
            team[j] = j in p.first[:3] if key=='E' else (wins.all() if key=='I' else wins.any())
            if team[j]!=old[j]:
                trace[j] = 2 if team[j] else 3
    if (team!=old).any():
        return team
