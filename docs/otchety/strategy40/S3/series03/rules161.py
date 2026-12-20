import numpy as np
from daily3 import frame,take
from roles3 import select
from author70 import _Queue


def run(d,g,marks,key,delays):
    o,k = g['o'],g['k']
    valid = np.isfinite(o)&(o>0)
    entry,exit_ = delays
    queue = _Queue(o.shape[1])
    team = np.zeros_like(d['fresh'])
    prot = np.zeros_like(team)
    held = np.zeros_like(k)
    orders = np.zeros_like(k,np.int8)
    fills = np.zeros_like(orders)
    age = np.zeros(o.shape[1],int)
    tested = np.zeros_like(age,bool)
    bought = tested.copy()
    seen = tested.copy()
    for i in np.flatnonzero(d['row']):
        t = i*9
        old = team[i-1]
        team[i] = old
        if marks[i]:
            p = frame(d,i)
            target = take(p)
            live = queue.held&old&(queue.sell_at<0)
            if key=='A':
                prot[i] = live&bought
            if key=='E':
                prot[i] = live
            if key=='D':
                prot[i] = age==1
            if key=='C':
                prot[i] = old&~tested
                if (target&~old&p.active).any():
                    tested |= old
            if key=='B':
                rank = np.r_[p.first,np.flatnonzero(~p.valid)]
                match = (age==2)&~seen&~target
                for j,u in zip(rank[match[rank]],rank[(target&~old)[rank]]):
                    if p.full[j] and p.full[u] and p.y[j]>=p.y[u]:
                        target[j] = prot[i,j] = True
                        target[u] = False
                team[i] = target
            else:
                team[i] = select(p,prot[i])
            age = np.where(team[i],age+1,0)
            seen &= team[i]
            tested &= team[i]
            bought[:] = False
            if (old!=team[i]).any():
                queue.change_right(t,old,team[i],k[t-1],True,entry,exit_,False)
        if key in 'AE':
            for a in range(t,t+9):
                queue.opening(a,o[a],team[i],fills[a])
                held[a] = queue.held
                if a>t:
                    queue.close(a-1,valid[a-1],k[a-1],team[i],entry,exit_,orders[a-1])
            queue.close(a,valid[a],k[a],team[i],entry,exit_,orders[a])
            bought |= (fills[t:t+9]>0).any(0)
        seen |= (valid[t:t+9]&k[t:t+9]).any(0)&team[i]
    out = dict(team=team,protection=prot)
    if key in 'AE':
        out.update(held=held,fills=fills,orders=orders)
    return out
