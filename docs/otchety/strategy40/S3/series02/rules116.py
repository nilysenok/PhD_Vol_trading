"""Reconcile completed K1 substitutions with the crossing history at each assignment."""
import numpy as np
import author70
from rules115 import selection as pairs


def measures(g,f):
    tape = author70.execute(g['o'],g['k'],g['right'],g['month'],1,1,False)
    n = len(f.ds)
    assigned = np.zeros((n,17,17,4),bool)
    samples = np.zeros((n,17,17,4),int)
    barriers = np.zeros((n,17,17,3))
    mask = f.fresh & np.isfinite(f.hh)
    scores = np.where(mask,f.hh,np.nan)
    edge = g['k'] & ~np.vstack([np.zeros((1,17),bool),g['k'][:-1]])
    activations = edge.reshape(-1,9,17).any(1)
    events = []
    carry = np.zeros(17,bool)
    days = np.flatnonzero(f.reset&f.row)
    for d,end in zip(days,np.r_[days[1:],n]):
        t = 9*d
        prior = g['right'][t-1]
        new = g['right'][t]
        current = [v for v in events if (tape['fills'][v[0]:t,v[5]]<0).any()]
        for i in np.flatnonzero(prior&~new):
            costs = [v[2] for v in current if v[1]==carry[i]]
            bar = np.median(costs) if costs else .001
            mark = .001+np.mean([v[3] for v in current]) if current else .001
            wait = .0005+np.mean([v[4] for v in current]) if current else 0
            for j in np.flatnonzero(new&~prior):
                both = np.where(scores[:d,j]>scores[:d,i],1,
                                np.where(scores[:d,j]<=scores[:d,i],0,-1))
                up = np.flatnonzero((both[1:]==1)&(both[:-1]==0))+1
                done = bad = 0
                for u in up:
                    stop = np.flatnonzero((both[u+1:]==0)|activations[u+1:d,j])
                    if len(stop):
                        done += 1
                        bad += int(both[u+1+stop[0]]==0)
                samples[d,i,j] = done,bad,len(costs),len(current)
                barriers[d,i,j] = np.round([bar,mark,wait],12)
                assigned[d,i,j,0] = 2*bad<done
                if d>=22 and f.fresh[[d-22,d-1]][:,[i,j]].all():
                    old,candidate = np.log(f.close[d-1,[i,j]]/f.close[d-22,[i,j]])
                    gap = round(candidate-old,12)
                    b,p,q = barriers[d,i,j]
                    assigned[d,i,j,1:] = gap>b,gap>p and (not current or round(candidate,12)>q),gap>.001
        held = tape['held'][t-1]
        prev = np.where(held&prior&~new&g['k'][t-1])[0]
        arrived = np.where(~held&~prior&new)[0]
        for i,j in zip(prev,arrived):
            sale = np.flatnonzero(tape['fills'][t:end*9,i]<0)
            buy = np.flatnonzero(tape['fills'][t:end*9,j]>0)
            if not len(sale) or not len(buy) or sale[0]>=buy[0] or not f.fresh[d-1,[i,j]].all():
                continue
            sell = t+sale[0]
            entry = t+buy[0]
            gap = np.log(g['o'][sell,i]/f.close[d-1,i])
            w = np.log(g['o'][entry,j]/f.close[d-1,j])
            h = np.log((g['o'][sell,i]+g['div'][sell,i])/f.close[d-1,i])
            events.append((entry,prior[i] and carry[i],.001+max(0,w-gap),max(0,h),max(0,w),j))
        carry = prior&new
    return assigned,samples,barriers


def selection(key,t,held,pending,old,g,stats):
    keep,matched = pairs(key,t,held,pending,old,g,stats)
    for i,j in matched:
        if stats[0][t//9,i,j,'ABCF'.index(key)]:
            keep[i] = False
    return keep,matched


def release(*args):
    return False
