import numpy as np

LIVE = 'ACD'


def decide(d,p,key,s,old,held,fills,trace):
    if p.init or key in 'BEF':
        return p.base if p.meeting else None
    h = held[-1].astype(bool)
    if key=='C':
        if p.meeting:
            s['want'] = p.base
        if 'want' in s:
            need = s['want']&old&~h
            if not need.any():
                return s.pop('want')
            trace[need] = 3
        return None
    partial = s.setdefault('scaled',np.zeros(17,bool))
    partial[(fills[-9:]!=0).any(0)] = False
    if 'new' in s:
        j = s.pop('new')
        partial[j] = h[j]
        return p.base
    if 'pair' in s:
        j,y = s.pop('pair')
        u = p.day-1
        if (partial[j] and h[j] and d['hour_k'][u,:,j].all()
                and np.isfinite(d['hour_o'][u,d['lag']-1,j])):
            trace[y] = 2
            s['new'] = y
            return old|(np.arange(17)==y)
        partial[j] = False
        return p.base
    if not p.meeting:
        return None
    leave = np.flatnonzero(h&~p.base&p.active&d['fresh'][p.day-1]&~partial)
    join = p.first[(p.base&~old&p.active)[p.first]]
    if h.sum()<3 and not (h&~old).any() and len(leave) and len(join):
        j = leave[0]
        trace[j] = 1
        partial[j] = True
        s['pair'] = j,join[0]
        return h
    return p.base


def size(g,x,key,lag):
    q = x['held'].astype(float)
    eligible = g['right']
    prices = g['c']
    up,down = lag
    checks = np.zeros_like(x['orders'])
    for j in range(q.shape[1]):
        entry = np.flatnonzero(x['fills'][:,j]>0)
        sales = np.flatnonzero(x['fills'][:,j]<0)
        starts = np.flatnonzero(eligible[:,j]&~np.r_[False,eligible[:-1,j]])
        for i,b in enumerate(entry):
            end = sales[i] if i<len(sales) else len(q)
            if key=='A':
                if x['reasons'][b//9,j]==2:
                    q[b:end,j] = .5
                cut = np.flatnonzero(x['reasons'][b//9+1:(end+8)//9,j]==1)+b//9+1
                for day in cut:
                    t = 9*day+down-1
                    if t<end and np.isfinite(g['o'][t,j]):
                        q[t:end,j] = .5
                continue
            start = starts[starts<=b][-1]
            if start==np.flatnonzero(x['events'])[0]*9 or (i and entry[i-1]>=start):
                continue
            decision = [u for u in (b-up,b-up-1) if u>=start and x['orders'][u,j]>0
                        and u+up+int(u%9!=8)==b]
            assert len(decision)==1
            if not g['k'][start-1:decision[0]+1,j].all():
                continue
            q[b:end,j] = 2/3
            if key=='E':
                continue
            peak = prices[b,j]
            for u in range(b+1,end):
                if not g['k'][b:u+1,j].all() or not eligible[u,j]:
                    break
                if not prices[u,j]>peak:
                    continue
                t = u+up+int(u%9!=8)
                checks[u,j] = 1
                known = t-1-(t%9!=0)
                if (t<end and np.isfinite(g['o'][t,j]) and g['k'][u:known+1,j].all()
                        and (eligible[u:t+1]==eligible[u]).all()):
                    q[t:end,j] = 1
                break
    return q,checks
