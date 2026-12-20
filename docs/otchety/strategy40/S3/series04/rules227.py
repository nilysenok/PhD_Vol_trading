import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    h = held[-1].astype(bool)
    order = s.get('before_sale',[])
    s['before_sale'] = s.get('order',np.array([],int))
    if p.init or p.meeting:
        seq = np.flatnonzero(p.base)
        score = np.where(p.valid,p.x,-np.inf)
        s['order'] = seq[np.argsort(-score[seq],kind='stable')]
    rank = s['order']
    team = p.base.copy()
    if key=='D' or (key=='A' and p.init):
        team[rank[2:]] = False
    elif not p.init:
        sales = (fills[-9:]<0).any(0)
        buys = (fills[-9:]>0).any(0)
        live = h&d['hour_k'][i-1,8]
        op = d['hour_o'].reshape(-1,17).round(12)
        def trade(j):
            z = np.flatnonzero(fills[:,j]<0)[-1]
            a = np.flatnonzero(fills[:z,j]>0)[-1]
            return z,op[a,j],op[z,j]
        if key=='A':
            if 'owner' in s:
                j = s['owner']
                if sales[j] or j not in rank[:2]:
                    trace[j] = 4
                    del s['owner']
            elif sales.sum()==1 and len(order)>=2 and sales[order[:2]].any():
                j = np.flatnonzero(sales)[0]
                y = order[0] if j==order[1] else order[1]
                z,paid,out = trade(j)
                if out>paid and live[y] and held[z-1,y] and y in rank[:2]:
                    trace[j] = 1
                    s['owner'] = y
            if 'owner' not in s:
                team[rank[2:]] = False
            else:
                trace[s['owner']] = 2
        elif key=='B':
            pending = s.setdefault('pending',np.zeros(17,bool))
            if 'lock' in s:
                j,price = s['lock']
                if d['fresh'][i-1,j] and d['c'][i-1,j].round(12)>price:
                    del s['lock']
                    trace[j] = 5
            for j in np.flatnonzero(sales&pending):
                z,paid,out = trade(j)
                if out<paid:
                    s['lock'] = j,out
                    trace[j] = 1
                    break
            pending[sales] = False
            if 'lock' in s:
                team[rank[2:]] = False
                trace[s['lock'][0]] = 2
            forced = old&~team&live
            trace[forced] = 3
            pending |= forced
        elif key in 'CF':
            if sales.sum()>=(2 if key=='C' else 1):
                s['narrow'] = True
                trace[sales] = 1
            elif buys.sum()==1:
                if s.get('narrow'):
                    trace[buys] = 5
                s['narrow'] = False
            if s.get('narrow'):
                free = rank[~live[rank]]
                team[free[1:]] = False
                trace[free[1:]] = 4
    return team if p.init or p.meeting or np.any(team!=old) else None
